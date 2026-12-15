"""Configuration of a physical scene asset."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal

from .pose import Pose


@dataclass(frozen=True, slots=True, kw_only=True)
class GaussianAssetConfig:
    """Local transform from a reconstructed splat to its simulated link."""

    file: str | Path
    pose_link: str
    pose: Pose = field(default_factory=Pose)
    scale: float = 1.0  # multiplier relative to the physical asset scale

    def __post_init__(self):
        if Path(self.file).suffix.lower() != ".ply" or not self.pose_link:
            raise ValueError("A Gaussian asset requires a PLY file and a pose link")
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Gaussian asset scale must be finite and positive")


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
    gaussian: GaussianAssetConfig | None = None
