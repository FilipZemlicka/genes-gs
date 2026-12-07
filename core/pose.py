"""Position and orientation shared by scene entities."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, isclose


@dataclass(frozen=True, slots=True)
class Pose:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        if len(self.position) != 3 or not all(isfinite(x) for x in self.position):
            raise ValueError("Pose.position must contain three finite values")
        if len(self.quaternion) != 4 or not all(isfinite(x) for x in self.quaternion):
            raise ValueError("Pose.quaternion must contain four finite WXYZ values")
        if not isclose(sum(x*x for x in self.quaternion), 1.0, abs_tol=1e-5):
            raise ValueError("Pose.quaternion must have unit length")
