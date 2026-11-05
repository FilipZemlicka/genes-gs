"""Synchronous pose/RGB bridge: every image corresponds to the supplied state."""
import json
import contextlib
import os
from pathlib import Path
import select
import subprocess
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
        np.savez(self.directory/"poses.npz", names=np.asarray(names),
                 positions=torch.cat(pos, 1).detach().cpu().numpy(),
                 quaternions=torch.cat(quat, 1).detach().cpu().numpy())
        self.process.stdin.write("RENDER\n")
        self.process.stdin.flush()
        self._expect("DONE")
        image = np.load(self.directory/"rgb.npy", allow_pickle=False)
        expected = (self.backend.num_envs, self.cfg["rendering"]["height"], self.cfg["rendering"]["width"], 3)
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

