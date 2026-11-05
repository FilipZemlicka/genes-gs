"""Compose teacher upper-body actions with the frozen walking controller."""

from __future__ import annotations
import torch

from .spec import G1_JOINT_NAMES, LEG_JOINT_NAMES, UPPER_JOINT_NAMES
from .locomotion import G1LocomotionPolicy


class HierarchicalG1Controller:
    num_upper_actions = len(UPPER_JOINT_NAMES)
    num_actions = num_upper_actions + 3

    def __init__(self, locomotion: G1LocomotionPolicy, lower: torch.Tensor, upper: torch.Tensor,
                 action_scale: torch.Tensor, smoothing: float = 0.25):
        self.locomotion = locomotion
        self.device = locomotion.device
        self.lower, self.upper = lower, upper
        self.upper_lower = lower[len(LEG_JOINT_NAMES):]
        self.upper_upper = upper[len(LEG_JOINT_NAMES):]
        self.action_scale = action_scale
        self.smoothing = float(smoothing)
        self.previous_upper = torch.zeros(locomotion.num_envs, self.num_upper_actions, device=self.device)
        self.command = torch.zeros(locomotion.num_envs, 3, device=self.device)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> None:
        self.previous_upper.index_fill_(0, env_ids, 0.0)
        self.command.index_fill_(0, env_ids, 0.0)
        self.locomotion.reset(env_ids)

    @torch.no_grad()
    def compute_targets(self, actions: torch.Tensor, q: torch.Tensor, dq: torch.Tensor,
                        base_quat: torch.Tensor, world_ang_vel: torch.Tensor) -> torch.Tensor:
        actions = actions.clamp(-1.0, 1.0)
        raw_upper = actions[:, :self.num_upper_actions] * self.action_scale
        upper = self.smoothing * self.previous_upper + (1.0 - self.smoothing) * raw_upper
        upper = torch.maximum(torch.minimum(upper, self.upper_upper), self.upper_lower)
        self.previous_upper.copy_(upper)
        self.command.copy_(actions[:, -3:] * self.locomotion.max_command)
        legs = self.locomotion(q[:, :12], dq[:, :12], base_quat, world_ang_vel, self.command)
        return torch.cat((legs, upper), dim=1)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return G1_JOINT_NAMES
