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
