from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np


class FFmpegVideoWriter:
    """Small dependency-free RGB video writer backed by the ffmpeg binary."""

    def __init__(self, path: str | Path, *, width: int, height: int, fps: int):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to write MP4 videos")
        self._process = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(int(fps)),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def add(self, image: np.ndarray) -> None:
        frame = np.asarray(image)
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected RGB frame {(self.height, self.width, 3)}, got {frame.shape}"
            )
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0.0, 255.0).astype(np.uint8)
        if self._process.stdin is None:
            raise RuntimeError("Video writer is already closed")
        self._process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self._process.stdin is None:
            return
        self._process.stdin.close()
        self._process.stdin = None
        stderr = self._process.stderr.read().decode("utf-8", errors="replace")
        return_code = self._process.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {stderr}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()



def robot_camera_pose(state, settings):
    """Return position/look-at/up in local world coordinates from a robot link."""
    import torch
    robot = state.robot
    index = robot.links.names.index(settings["link"])
    position = robot.links.position[0,index]
    quaternion = robot.links.quaternion[0,index]  # WXYZ
    def rotate(vector):
        v = torch.as_tensor(vector,dtype=position.dtype,device=position.device)
        xyz = quaternion[1:]
        t = 2*torch.linalg.cross(xyz,v)
        return v+quaternion[0]*t+torch.linalg.cross(xyz,t)
    return (position+rotate(settings["position_offset"]),
            position+rotate(settings["look_at_offset"]),rotate((0.,0.,1.)))


def select_video_camera(cameras, name, **overrides):
    if name not in cameras:
        raise ValueError(f"Unknown video camera {name!r}. Available cameras: {', '.join(cameras)}")
    return {name: {**cameras[name], **overrides, "enabled": True}}


def update_evaluation_camera(env, settings):
    if settings["view"] != "robot":
        return
    position, look_at, up = robot_camera_pose(env.state,settings["robot"])
    # Genesis camera poses are local to the selected world (env 0 here).
    env.sim.cameras[settings.get("camera", "evaluation")].set_pose(pos=position,lookat=look_at,up=up)
    env.sim.invalidate_state_cache()
