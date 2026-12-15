"""Scanned room in simulator world coordinates."""
from math import sqrt

from core import Pose, RoomConfig


DIRECTORY = "data/rooms/room"
QUATERNION = (0.707, -0.012, 0.012, -0.707)
QUATERNION_NORM = sqrt(sum(value * value for value in QUATERNION))

CONFIG = RoomConfig(
    gaussian_file=f"{DIRECTORY}/gaussians/splat_2.ply",
    pose=Pose(position=(0.0, 0.0, 1.7),
              quaternion=tuple(value / QUATERNION_NORM for value in QUATERNION)),
    scale=3.634,
)
