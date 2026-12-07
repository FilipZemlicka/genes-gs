"""Current scene data, independent of Genesis, task logic and policies.

N = number of parallel environments, J = number of named scalar joints,
L = number of links. Entity positions are local to each environment, in metres;
quaternions use WXYZ. Revolute joint coordinates use rad/rad/s; prismatic
coordinates use m/m/s. Cartesian velocities use world-aligned environment axes.
Camera poses are world-space poses of individual configured cameras.
All tensors returned by Genesis.get_state() are detached copies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass(slots=True)
class JointState:
    names: tuple[str, ...]
    position: torch.Tensor                 # [N, J]
    velocity: torch.Tensor                 # [N, J]
    child_link_names: tuple[str, ...] = ()
    _child_link_indices: torch.Tensor | None = field(default=None, repr=False)
    _links: LinkState | None = field(default=None, repr=False)

    @property
    def child_links(self) -> LinkState:
        """Spatial states of attached bodies, in this joint-name order.

        Joint q/dq are scalar coordinates, not Cartesian poses. This property
        provides the child LINK frames, not separate joint-anchor frames.
        Gathered tensors are allocated only when this property is requested.
        """
        if self._links is None or self._child_link_indices is None:
            raise RuntimeError("Child-link feedback is available on JointState from Genesis.get_state()")
        ids = self._child_link_indices
        return LinkState(
            names=self.child_link_names,
            position=self._links.position.index_select(1, ids),
            quaternion=self._links.quaternion.index_select(1, ids),
            linear_velocity=self._links.linear_velocity.index_select(1, ids),
            angular_velocity=self._links.angular_velocity.index_select(1, ids),
            parent_names=(tuple(self._links.parent_names[self._links.names.index(name)]
                                for name in self.child_link_names) if self._links.parent_names else ()),
            center_of_mass=(self._links.center_of_mass.index_select(1, ids)
                            if self._links.center_of_mass is not None else None),
            mass=self._links.mass.index_select(-1, ids) if self._links.mass is not None else None,
        )


@dataclass(slots=True)
class LinkState:
    names: tuple[str, ...]
    position: torch.Tensor                 # [N, L, 3]
    quaternion: torch.Tensor               # [N, L, 4], WXYZ
    linear_velocity: torch.Tensor | None = None   # [N, L, 3], m/s at exported origin
    angular_velocity: torch.Tensor | None = None  # [N, L, 3], rad/s
    parent_names: tuple[str | None, ...] = ()  # model topology, None for roots
    center_of_mass: torch.Tensor | None = None  # [N, L, 3], same axes as position
    mass: torch.Tensor | None = None            # [N, L] or [L], kg

    def __post_init__(self):
        # Manually constructed static states can omit velocities. Genesis always
        # supplies the actual values; no zero defaults are used for live feedback.
        if self.linear_velocity is None:
            self.linear_velocity = torch.zeros_like(self.position)
        if self.angular_velocity is None:
            self.angular_velocity = torch.zeros_like(self.position)

    def as_tensor(self) -> torch.Tensor:
        """Pack [N, L, 13]: xyz, quaternion WXYZ, linear xyz, angular xyz.

        Concatenation is explicit so unused packed states cost no extra memory.
        """
        return torch.cat((self.position, self.quaternion,
                          self.linear_velocity, self.angular_velocity), dim=-1)


@dataclass(slots=True)
class AssetState:
    name: str
    position: torch.Tensor                 # [N, 3], entity root
    quaternion: torch.Tensor               # [N, 4], entity root, WXYZ
    linear_velocity: torch.Tensor          # [N, 3]
    angular_velocity: torch.Tensor         # [N, 3]
    joints: JointState
    links: LinkState


@dataclass(slots=True)
class ContactState:
    """Optional robot/chair contact pairs; IDs are solver-global within one world."""
    link_a: torch.Tensor                  # [N, C]
    link_b: torch.Tensor                  # [N, C]
    force: torch.Tensor                   # [N, C, 3]
    valid: torch.Tensor                   # [N, C]
    robot_link_names: tuple[str, ...]
    robot_link_ids: tuple[int, ...]
    chair_link_ids: tuple[int, ...]


@dataclass(slots=True)
class RobotState(AssetState):
    """Robot data; joints follow RobotConfig.joint_names when provided."""
    contacts: ContactState | None = None


@dataclass(slots=True)
class CameraState:
    name: str
    env_index: int
    position: torch.Tensor                 # [3], world coordinates
    quaternion: torch.Tensor               # [4], WXYZ
    look_at: torch.Tensor                  # [3], world coordinates
    up: torch.Tensor                       # [3]
    width: int
    height: int
    fov: float                             # vertical field of view in degrees
    rgb: torch.Tensor | None = None        # optional [H, W, 3], uint8 on CPU


@dataclass(slots=True)
class RoomState:
    name: str
    position: torch.Tensor                 # [N, 3], local to each environment
    quaternion: torch.Tensor               # [N, 4], WXYZ
    geometry: AssetState | None            # None for a GS-only room
    gaussian_file: Path | None


@dataclass(slots=True)
class SceneState:
    robot: RobotState
    assets: dict[str, AssetState]
    cameras: dict[str, CameraState]
    room: RoomState | None
    num_envs: int
    env_origins: torch.Tensor               # [N, 3], visualization offsets
    step_count: int
    simulation_time: float
    stage: torch.Tensor | None = None       # [N], int64; current task stage
    stage_elapsed: torch.Tensor | None = None  # [N], float64; seconds in that stage

    def __post_init__(self):
        if self.stage is None:
            self.stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.env_origins.device)
        if self.stage_elapsed is None:
            self.stage_elapsed = torch.zeros(self.num_envs, dtype=torch.float64, device=self.env_origins.device)

