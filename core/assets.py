"""Configuration of a physical scene asset."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .pose import Pose


@dataclass(frozen=True, slots=True, kw_only=True)
class AssetConfig:
    name: str
    file: str | Path | None = None
    morph: Literal["urdf", "mesh"] = "urdf"
    pose: Pose = field(default_factory=Pose)
    fixed: bool = False
    scale: float = 1.0
    collision: bool = True
    visualization: bool = True
    merge_fixed_links: bool = False
