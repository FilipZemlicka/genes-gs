"""Typed description of what to spawn, without constructing a simulator.

Example:
    scenario = Scenario(
        robot=RobotConfig(name="g1", file="data/robot/g1/urdf/g1_mygym.urdf"),
        assets=(AssetConfig(name="chair", file="data/assets/chair/urdf/chair.urdf",
                            pose=Pose(position=(0.9, 0.0, 0.03)), fixed=True),),
        num_envs=16,
        env_spacing=(3.0, 3.0),
    )
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, isclose
from pathlib import Path
from typing import Literal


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


@dataclass(frozen=True, slots=True, kw_only=True)
class RobotConfig(AssetConfig):
    joint_names: tuple[str, ...] = ()        # empty = all scalar joints in model order
    initial_joint_positions: tuple[float, ...] = ()
    kp: float | tuple[float, ...] = 100.0
    kd: float | tuple[float, ...] = 2.0
    force_limit: float | tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RoomConfig(AssetConfig):
    name: str = "room"
    morph: Literal["urdf", "mesh"] = "mesh"
    fixed: bool = True
    gaussian_file: str | Path | None = None  # metadata for a future GS renderer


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


@dataclass(frozen=True, slots=True, kw_only=True)
class Scenario:
    robot: RobotConfig
    assets: tuple[AssetConfig, ...] = ()
    cameras: tuple[CameraConfig, ...] = ()
    room: RoomConfig | None = None
    num_envs: int = 1
    env_spacing: tuple[float, float] = (3.0, 3.0)
    dt: float = 0.005
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    backend: Literal["cpu", "cuda"] = "cpu"
    seed: int = 1
    headless: bool = True                  # False opens the interactive viewer
    real_time: bool = False                # pace physics against wall-clock time
    task_name: str = "chairman"
    stage_time_limits: tuple[float, ...] = (20., 20., 20., 20., 20., 20.)  # seconds
    reset_curriculum_enabled: bool = True
    snapshot_probability: float = 0.1
    snapshot_capacity_per_stage: int = 1024
    stage0_reset_probability: float = 0.2   # remaining probability: available snapshots
    enable_disk_load: bool = False
    enable_disk_save: bool = False
    disk_save_probability: float = 0.01  # conditional on recording a RAM snapshot
    snapshot_directory: str | Path = "outputs/snapshots/chairman"
    ground: bool = True
    collision: bool = True
    self_collision: bool = False
    adjacent_collision: bool = False
    neutral_collision: bool = False
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])

    def __post_init__(self):
        if not self.task_name.isidentifier():
            raise ValueError("Scenario.task_name must be a task module name")
        if not self.stage_time_limits or any(not isfinite(t) or t <= 0 for t in self.stage_time_limits):
            raise ValueError("stage_time_limits must contain positive finite times in seconds")
        if type(self.reset_curriculum_enabled) is not bool:
            raise ValueError("reset_curriculum_enabled must be boolean")
        if type(self.enable_disk_load) is not bool or type(self.enable_disk_save) is not bool:
            raise ValueError("enable_disk_load and enable_disk_save must be boolean")
        if not isinstance(self.snapshot_directory, (str, Path)) or not str(self.snapshot_directory).strip():
            raise ValueError("snapshot_directory must be a nonempty path")
        for probability in (self.snapshot_probability, self.stage0_reset_probability, self.disk_save_probability):
            if not isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Snapshot/reset probabilities must lie in [0, 1]")
        if type(self.snapshot_capacity_per_stage) is not int or self.snapshot_capacity_per_stage < 1:
            raise ValueError("snapshot_capacity_per_stage must be a positive integer")
        if type(self.num_envs) is not int or self.num_envs < 1:
            raise ValueError("Scenario.num_envs must be a positive integer")
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Scenario.dt must be finite and positive")
        if len(self.env_spacing) != 2 or any(not isfinite(x) or x < 0 for x in self.env_spacing):
            raise ValueError("Scenario.env_spacing needs two non-negative finite values")
        if len(self.gravity) != 3 or not all(isfinite(x) for x in self.gravity):
            raise ValueError("Scenario.gravity needs three finite values")
        if self.backend not in {"cpu", "cuda"}:
            raise ValueError("Scenario.backend must be cpu or cuda")
        if type(self.headless) is not bool or type(self.real_time) is not bool:
            raise ValueError("Scenario.headless and real_time must be booleans")
        entities = (self.robot, *self.assets, *((self.room,) if self.room else ()))
        names = [entity.name for entity in entities] + [camera.name for camera in self.cameras]
        if self.ground:
            names.append("ground")
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("Scenario names must be non-empty and unique")
        for entity in entities:
            if entity.morph not in {"urdf", "mesh"}:
                raise ValueError(f"Unsupported morph: {entity.morph}")
            if not isfinite(entity.scale) or entity.scale <= 0:
                raise ValueError("Entity scale must be finite and positive")
            if entity.file is None and entity is not self.room:
                raise ValueError(f"Physical entity {entity.name!r} needs a file")
        if len(set(self.robot.joint_names)) != len(self.robot.joint_names):
            raise ValueError("Robot joint_names must be unique")
        for camera in self.cameras:
            if not 0 <= camera.env_index < self.num_envs:
                raise ValueError(f"Camera {camera.name!r} has an invalid env_index")
            if type(camera.width) is not int or type(camera.height) is not int or min(camera.width, camera.height) < 1:
                raise ValueError("Camera resolution must contain positive integers")
            if not 0 < camera.fov < 180:
                raise ValueError("Camera fov must lie in (0, 180)")
            for vector in (camera.position, camera.look_at, camera.up):
                if len(vector) != 3 or not all(isfinite(x) for x in vector):
                    raise ValueError("Camera vectors must contain three finite values")
            direction = tuple(a-b for a, b in zip(camera.look_at, camera.position))
            cross = (direction[1]*camera.up[2]-direction[2]*camera.up[1],
                     direction[2]*camera.up[0]-direction[0]*camera.up[2],
                     direction[0]*camera.up[1]-direction[1]*camera.up[0])
            if sum(x*x for x in cross) < 1e-12:
                raise ValueError("Camera view direction and up must be nonzero and nonparallel")

    @property
    def num_stages(self) -> int:
        return len(self.stage_time_limits)

    def resolve_path(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        return (Path(self.project_root) / path).resolve()
