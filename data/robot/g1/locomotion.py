"""Torch-only batched inference for Unitree's recurrent G1 walking policy."""

from __future__ import annotations

from pathlib import Path
import torch

from .spec import LEG_DEFAULTS, LEG_JOINT_NAMES


class G1LocomotionPolicy:
    num_observations = 47
    num_actions = 12
    max_command_values = (0.8, 0.5, 1.57)

    def __init__(self, checkpoint: str | Path, num_envs: int, device: torch.device, control_dt: float = 0.02):
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.control_dt = float(control_dt)
        exported = torch.jit.load(str(Path(checkpoint).expanduser().resolve()), map_location=self.device)
        exported.eval()
        memory_state = exported.memory.state_dict()
        input_size = int(memory_state["weight_ih_l0"].shape[1])
        hidden_size = int(memory_state["weight_hh_l0"].shape[1])
        self.memory = torch.nn.LSTM(input_size, hidden_size).to(self.device).eval()
        self.memory.load_state_dict(memory_state)
        self.memory.requires_grad_(False)
        self.memory.flatten_parameters()
        self.actor = exported.actor
        self.hidden_state = torch.zeros(1, num_envs, hidden_size, device=self.device)
        self.cell_state = torch.zeros(1, num_envs, hidden_size, device=self.device)
        self.previous_action = torch.zeros(num_envs, 12, device=self.device)
        self.elapsed_time = torch.zeros(num_envs, device=self.device)
        self.defaults = torch.tensor(LEG_DEFAULTS, device=self.device)
        self.command_scale = torch.tensor((2.0, 2.0, 0.25), device=self.device)
        self.max_command = torch.tensor(self.max_command_values, device=self.device)
        self.lower = torch.tensor(
            (-2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
             -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618), device=self.device)
        self.upper = torch.tensor(
            (2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
             2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618), device=self.device)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.hidden_state.zero_(); self.cell_state.zero_()
            self.previous_action.zero_(); self.elapsed_time.zero_()
            return
        ids = env_ids.to(self.device, dtype=torch.long)
        self.hidden_state.index_fill_(1, ids, 0.0)
        self.cell_state.index_fill_(1, ids, 0.0)
        self.previous_action.index_fill_(0, ids, 0.0)
        self.elapsed_time.index_fill_(0, ids, 0.0)

    @staticmethod
    def projected_gravity(quat_wxyz: torch.Tensor) -> torch.Tensor:
        quat = quat_wxyz / quat_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        w, x, y, z = quat.unbind(-1)
        return torch.stack((2 * (-z*x + w*y), -2 * (z*y + w*x), 1 - 2*(w*w + z*z)), -1)

    @staticmethod
    def rotate_world_to_body(quat_wxyz: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        q_w = quat_wxyz[:, :1]
        q_xyz = -quat_wxyz[:, 1:]
        cross = 2.0 * torch.linalg.cross(q_xyz, vector, dim=1)
        return vector + q_w * cross + torch.linalg.cross(q_xyz, cross, dim=1)

    @torch.no_grad()
    def build_observation(self, q: torch.Tensor, dq: torch.Tensor, base_quat: torch.Tensor,
                          world_ang_vel: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        command = torch.maximum(torch.minimum(command, self.max_command), -self.max_command)
        body_ang_vel = self.rotate_world_to_body(base_quat, world_ang_vel)
        gravity = self.projected_gravity(base_quat)
        self.elapsed_time.add_(self.control_dt)
        phase = torch.remainder(self.elapsed_time, 0.8) / 0.8
        return torch.cat((
            body_ang_vel * 0.25,
            gravity,
            command * self.command_scale,
            q - self.defaults,
            dq * 0.05,
            self.previous_action,
            torch.sin(2 * torch.pi * phase)[:, None],
            torch.cos(2 * torch.pi * phase)[:, None],
        ), dim=1)

    @torch.no_grad()
    def __call__(self, q: torch.Tensor, dq: torch.Tensor, base_quat: torch.Tensor,
                 world_ang_vel: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        obs = self.build_observation(q, dq, base_quat, world_ang_vel, command)
        recurrent, (hidden, cell) = self.memory(
            obs.unsqueeze(0), (self.hidden_state, self.cell_state)
        )
        self.hidden_state.copy_(hidden)
        self.cell_state.copy_(cell)
        action = self.actor(recurrent.squeeze(0))
        self.previous_action.copy_(action)
        return torch.maximum(torch.minimum(self.defaults + 0.25 * action, self.upper), self.lower)


__all__ = ["G1LocomotionPolicy", "LEG_JOINT_NAMES"]
