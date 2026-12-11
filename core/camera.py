"""Camera placement and rendering configuration."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraConfig:
    name: str
    position: tuple[float, float, float] = (2.2, -2.2, 1.55)
    look_at: tuple[float, float, float] = (0.0, 0.0, 0.9)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    width: int = 640
    height: int = 480
    fov: float = 50.0
    env_index: int = 0

    def scene_pose(self, links):
        """Return position, look-at and up in the selected environment's local frame."""
        return self.position, self.look_at, self.up


@dataclass(frozen=True, slots=True, kw_only=True)
class MountedCameraConfig(CameraConfig):
    """Interpret position, look_at and up in the frame of a robot link."""
    link: str

    def scene_pose(self, links):
        import torch

        index = links.names.index(self.link)
        position = links.position[self.env_index, index]
        quaternion = links.quaternion[self.env_index, index]
        xyz = quaternion[1:]

        def rotate(vector):
            vector = position.new_tensor(vector)
            cross = 2 * torch.linalg.cross(xyz, vector)
            return vector + quaternion[0] * cross + torch.linalg.cross(xyz, cross)

        return position + rotate(self.position), position + rotate(self.look_at), rotate(self.up)
