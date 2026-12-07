"""Robot model, rendering resources and scalar-joint physics configuration."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from .assets import AssetConfig

JointValues = float | tuple[float, ...] | Mapping[str, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class RobotConfig(AssetConfig):
    # file remains supported; urdf_file is an explicit alternative for URDF robots.
    urdf_file: str | Path | None = None
    gaussian_dir: str | Path | None = None
    gaussian_files: Mapping[str, str | Path] = field(default_factory=dict)  # link -> PLY

    joint_names: tuple[str, ...] = ()  # empty = all scalar joints in model order
    link_names: tuple[str, ...] = ()   # required links; feedback still exports all links
    base_link_name: str | None = None  # optional assertion against the loaded model
    links_to_keep: tuple[str, ...] = ()

    initial_joint_positions: tuple[float, ...] = ()
    kp: JointValues = 100.0           # actuator position gain
    kd: JointValues = 2.0             # actuator velocity gain
    stiffness: JointValues | None = None  # passive spring, distinct from kp
    damping: JointValues | None = None    # passive joint damping, distinct from kd
    armature: JointValues | None = None
    frictionloss: JointValues | None = None
    force_limit: JointValues | None = None  # symmetric actuator force/torque magnitude
    velocity_limit: JointValues | None = None  # position-target rate, not a hard speed constraint
    joint_lower_limits: JointValues | None = None
    joint_upper_limits: JointValues | None = None

    convexify: bool | None = None
    recompute_inertia: bool = False
    requires_jac_and_IK: bool = True
    friction: float | None = None  # contact friction, distinct from joint frictionloss
    density: float | None = None   # used by Genesis when estimating mass from geometry
    gravity_compensation: float = 0.0

    def __post_init__(self):
        if self.urdf_file is not None:
            if self.morph != "urdf":
                raise ValueError("Robot urdf_file requires morph='urdf'")
            if self.file is not None and Path(self.file) != Path(self.urdf_file):
                raise ValueError("Robot file and urdf_file must refer to the same model")
            object.__setattr__(self, "file", self.urdf_file)
        for name in ("file", "urdf_file", "gaussian_dir"):
            value = getattr(self, name)
            if value is not None:
                self._validate_path(value, name)
        if not isinstance(self.gaussian_files, Mapping):
            raise ValueError("Robot gaussian_files must map link names to paths")
        for name, path in self.gaussian_files.items():
            self._validate_names((name,), "gaussian_files")
            self._validate_path(path, "gaussian_files")
        for name in ("joint_names", "link_names", "links_to_keep"):
            self._validate_names(getattr(self, name), name)
        if self.base_link_name is not None:
            self._validate_names((self.base_link_name,), "base_link_name")
        for name in ("fixed", "collision", "visualization", "merge_fixed_links",
                     "recompute_inertia", "requires_jac_and_IK"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Robot {name} must be boolean")
        if self.convexify is not None and type(self.convexify) is not bool:
            raise ValueError("Robot convexify must be boolean or None")
        if self.morph != "urdf" and (self.links_to_keep or self.merge_fixed_links):
            raise ValueError("Robot link merging options require morph='urdf'")
        for name in ("kp", "kd", "stiffness", "damping", "armature", "frictionloss",
                     "force_limit", "velocity_limit", "joint_lower_limits", "joint_upper_limits"):
            value = getattr(self, name)
            if value is None:
                continue
            values = self.joint_values(value, self.joint_names, name)
            if name in ("kp", "kd", "stiffness", "damping", "armature", "frictionloss") and any(x < 0 for x in values):
                raise ValueError(f"Robot {name} must be non-negative")
            if name in ("force_limit", "velocity_limit") and any(x <= 0 for x in values):
                raise ValueError(f"Robot {name} must be positive")
        if (self.joint_lower_limits is None) != (self.joint_upper_limits is None):
            raise ValueError("Robot joint_lower_limits and joint_upper_limits must be supplied together")
        if self.initial_joint_positions:
            self.joint_values(self.initial_joint_positions, self.joint_names, "initial_joint_positions")
        if self.joint_names and self.joint_lower_limits is not None:
            lower = self.joint_values(self.joint_lower_limits, self.joint_names, "joint_lower_limits")
            upper = self.joint_values(self.joint_upper_limits, self.joint_names, "joint_upper_limits")
            if any(a >= b for a, b in zip(lower, upper)):
                raise ValueError("Robot joint lower limits must be below upper limits")
            if self.initial_joint_positions and any(not a <= q <= b for a, q, b in zip(lower, self.initial_joint_positions, upper)):
                raise ValueError("Robot initial_joint_positions exceed configured joint limits")
        if self.friction is not None and (not isfinite(self.friction) or not .01 <= self.friction <= 5.):
            raise ValueError("Robot friction must lie in [0.01, 5]")
        if self.density is not None and (not isfinite(self.density) or self.density <= 0):
            raise ValueError("Robot density must be finite and positive")
        if not isfinite(self.gravity_compensation):
            raise ValueError("Robot gravity_compensation must be finite")

    @staticmethod
    def _validate_names(names, label):
        if isinstance(names, str) or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError(f"Robot {label} must contain nonempty names")
        if len(set(names)) != len(names):
            raise ValueError(f"Robot {label} must contain unique names")

    @staticmethod
    def _validate_path(path, label):
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError(f"Robot {label} must contain nonempty paths")

    @staticmethod
    def joint_values(value: JointValues, names: tuple[str, ...], label: str) -> tuple[float, ...]:
        """Resolve a scalar, ordered vector or complete name mapping.

        Without known model names, defer length/key checks until the model is loaded.
        """
        if isinstance(value, Mapping):
            RobotConfig._validate_names(tuple(value), label)
            if names and set(value) != set(names):
                raise ValueError(f"Robot {label} keys must match joint_names")
            values = tuple(value[name] for name in names) if names else tuple(value.values())
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values = (value,) * (len(names) or 1)
        else:
            try:
                values = tuple(value)
            except TypeError as exc:
                raise ValueError(f"Robot {label} needs a scalar, vector or joint-name mapping") from exc
            if names and len(values) != len(names):
                raise ValueError(f"Robot {label} needs {len(names)} values in joint_names order")
        if not values or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x) for x in values):
            raise ValueError(f"Robot {label} must contain finite numbers")
        return values
