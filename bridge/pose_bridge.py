"""Synchronous pose/RGB bridge: every image corresponds to the supplied state."""
import json
import contextlib
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import numpy as np
import torch
from utils.config import ROOT


def camera_matrix(position, lookat, up):
    z = np.asarray(position, dtype=np.float32)-np.asarray(lookat, dtype=np.float32)
    if np.linalg.norm(z) < 1e-8:
        raise ValueError("Camera position and lookat coincide")
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=np.float32), z)
    if np.linalg.norm(x) < 1e-8:
        raise ValueError("Camera up is parallel to view direction")
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(z, x), z), axis=-1)


class PoseBridge:
    @classmethod
    def from_scenario(cls, scenario, settings):
        rendering = {key: settings[key] for key in ("python", "gs_root", "cuda_home",
                                                     "compile_jobs", "timeout_seconds")}
        for key in ("python", "gs_root"):
            # Keep the virtualenv's Python symlink so Python sees its pyvenv.cfg.
            rendering[key] = str((Path(scenario.project_root) / Path(rendering[key]).expanduser()).absolute())
        cuda_home = rendering["cuda_home"] or os.environ.get("CUDA_HOME")
        if cuda_home:
            rendering["cuda_home"] = str(scenario.resolve_path(Path(cuda_home).expanduser()))
        else:
            candidates = (Path(sys.prefix) / "targets/x86_64-linux", Path(sys.prefix))
            rendering["cuda_home"] = next((str(path) for path in candidates if (path / "bin/nvcc").is_file()), None)

        assets = {}
        for asset in scenario.assets:
            spec = settings["assets"].get(asset.name)
            if spec is None:
                raise ValueError(f"GS camera needs a Gaussian file and pose_link for asset {asset.name!r}")
            assets[asset.name] = {**spec, "scale": spec.get("scale", asset.scale)}
        if scenario.robot.gaussian_dir is None:
            raise ValueError("GS camera needs a robot Gaussian directory")
        return cls(None, {"rendering": rendering, "assets": assets, "room": settings["room"],
                          "robot": {"gaussian_dir": str(scenario.resolve_path(scenario.robot.gaussian_dir))}})

    def __init__(self, backend, cfg):
        self.backend, self.cfg = backend, cfg
        self.process = None
        self.temp = tempfile.TemporaryDirectory(prefix="genes_gs_bridge_")
        self.directory = Path(self.temp.name)
        (self.directory/"config.json").write_text(json.dumps(cfg))
        rendering = cfg["rendering"]
        python = Path(rendering["python"]).expanduser()
        if not python.is_file():
            self.close()
            raise FileNotFoundError(f"GS worker Python not found: {python}")
        env = os.environ.copy()
        # Use the renderer's independent Python environment, with only v2 sources.
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
        if rendering.get("cuda_home"):
            cuda = Path(rendering["cuda_home"]).expanduser()
            if not (cuda/"bin/nvcc").is_file():
                self.close()
                raise FileNotFoundError(f"CUDA compiler not found under rendering.cuda_home: {cuda}")
            env["CUDA_HOME"] = str(cuda)
            # Conda's target/bin/nvcc is a symlink. Resolve it so nvcc can find
            # the adjacent nvcc.profile and its complete toolchain paths.
            env["PYTORCH_NVCC"] = str((cuda/"bin/nvcc").resolve())
            env["PATH"] = os.pathsep.join((str(cuda/"bin"), str(cuda/"nvvm/bin"), env["PATH"]))
        env["MAX_JOBS"] = str(rendering["compile_jobs"])
        try:
            self.process = subprocess.Popen([str(python), str(ROOT/"gs-playground/worker.py"), str(self.directory)],
                                            cwd=rendering["gs_root"], env=env,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self._expect("READY")
        except BaseException:
            self.close()
            raise

    def _expect(self, expected):
        ready, _, _ = select.select([self.process.stdout], [], [], self.cfg["rendering"]["timeout_seconds"])
        if not ready:
            raise TimeoutError(f"GS worker did not respond with {expected}")
        message = self.process.stdout.readline().strip()
        if message != expected:
            raise RuntimeError(f"GS worker failed: expected {expected}, received {message!r}; see worker stderr")

    def render(self):
        positions, quaternions = self.backend.link_poses()
        names = list(self.backend.link_names)
        pos, quat = [positions], [quaternions]
        for name in self.backend.scene_spec["entities"]:
            p, q = self.backend.asset_pose(name)
            names.append("asset:"+name)
            pos.append(p[:, None])
            quat.append(q[:, None])
        settings = self.cfg["rendering"]
        expected = (self.backend.num_envs, settings["height"], settings["width"], 3)
        return self._render(names, pos, quat, expected)

    def render_camera(self, state, camera):
        """Render a CameraConfig from one SceneState, returning CPU uint8 [H, W, 3]."""
        if not 0 <= camera.env_index < state.num_envs:
            raise ValueError(f"Camera {camera.name!r} has an invalid env_index")
        env = slice(camera.env_index, camera.env_index + 1)
        robot = state.robot.links
        names = list(robot.names)
        positions, quaternions = [robot.position[env]], [robot.quaternion[env]]
        for name, spec in self.cfg["assets"].items():
            links = state.assets[name].links
            index = links.names.index(spec["pose_link"])
            names.append("asset:" + name)
            positions.append(links.position[env, index:index + 1])
            quaternions.append(links.quaternion[env, index:index + 1])
        pos, look_at, up = camera.scene_pose(robot)
        expected = (1, camera.height, camera.width, 3)
        rgb = self._render(
            names, positions, quaternions, expected,
            camera_position=torch.as_tensor(pos).detach().cpu().numpy(),
            camera_look_at=torch.as_tensor(look_at).detach().cpu().numpy(),
            camera_up=torch.as_tensor(up).detach().cpu().numpy(), camera_fov=camera.fov,
            camera_width=camera.width, camera_height=camera.height,
        )
        return (rgb[0] * 255).round().to(torch.uint8)

    def _render(self, names, positions, quaternions, expected, **camera):
        np.savez(self.directory/"poses.npz", names=np.asarray(names),
                 positions=torch.cat(positions, 1).detach().cpu().numpy(),
                 quaternions=torch.cat(quaternions, 1).detach().cpu().numpy(), **camera)
        self.process.stdin.write("RENDER\n")
        self.process.stdin.flush()
        self._expect("DONE")
        image = np.load(self.directory/"rgb.npy", allow_pickle=False)
        if image.shape != expected or not np.isfinite(image).all():
            raise RuntimeError(f"Invalid GS image batch: {image.shape}, expected {expected}")
        return torch.from_numpy(image.copy()).float().clamp(0, 1)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write("STOP\n")
                    self.process.stdin.flush()
                    self.process.wait(timeout=5)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
            with contextlib.suppress(BrokenPipeError):
                self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
        self.temp.cleanup()

