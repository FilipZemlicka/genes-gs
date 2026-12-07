"""Room asset and Gaussian renderer metadata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .assets import AssetConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class RoomConfig(AssetConfig):
    name: str = "room"
    morph: Literal["urdf", "mesh"] = "mesh"
    fixed: bool = True
    gaussian_file: str | Path | None = None  # metadata for a future GS renderer
