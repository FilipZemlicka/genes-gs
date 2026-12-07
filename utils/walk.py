"""G1 walking inference and batched state management in one place.

walk(command, robot) maps body-frame [vx, vy, yaw_rate] and RobotState to
12 leg targets. The frozen motion.pt policy supports 50 Hz and legacy 20 Hz.
All recurrent state is owned by the controller and can be reset per environment.
"""
from __future__ import annotations

from math import isclose
from pathlib import Path
import torch

from core.state import RobotState
from configs.g1 import G1_CONFIG, LEG_DEFAULTS, LEG_JOINT_NAMES, MOTION_CHECKPOINT

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / MOTION_CHECKPOINT


class WalkingController:
    """Stateful batched walking: walk(command, RobotState) -> [num_envs, 12].

    Create once per vector environment; keep LSTM state between physics steps.
    """
    joint_names = LEG_JOINT_NAMES
    command_names = ("vx", "vy", "yaw_rate")
    num_observations = 47
    num_actions = 12
    max_command_values = (0.8, 0.5, 1.57)

    def __init__(self, num_envs: int, device, checkpoint=DEFAULT_CHECKPOINT, control_dt=0.02):
        if not any(isclose(control_dt, period, abs_tol=1e-8) for period in (.02, .05)):
            raise ValueError("motion.pt supports 50 Hz (0.02 s) or legacy 20 Hz (0.05 s) control")
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self._joint_indices = {}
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
        self.lower = torch.tensor([G1_CONFIG.joint_lower_limits[name] for name in LEG_JOINT_NAMES], device=self.device)
        self.upper = torch.tensor([G1_CONFIG.joint_upper_limits[name] for name in LEG_JOINT_NAMES], device=self.device)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.hidden_state.zero_(); self.cell_state.zero_()
            self.previous_action.zero_(); self.elapsed_time.zero_()
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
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
    def _compute_targets(self, q: torch.Tensor, dq: torch.Tensor, base_quat: torch.Tensor,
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


    @torch.no_grad()
    def walk(self, command: torch.Tensor, robot: RobotState) -> torch.Tensor:
        """Return [num_envs, 12] leg angles in LEG_JOINT_NAMES order.

        command[:, 0:2] is body-frame linear velocity in m/s;
        command[:, 2] is yaw angular velocity in rad/s, not a target heading.
        Joint feedback, quaternion and angular velocity come from RobotState.
        This evaluates the walking model once, without stepping the simulator.
        """
        command = torch.as_tensor(command, dtype=torch.float32, device=self.device)
        if command.shape != (self.num_envs, 3) or not torch.isfinite(command).all():
            raise ValueError(f"Walking command must be finite with shape {(self.num_envs, 3)}")
        names = robot.joints.names
        if names not in self._joint_indices:
            index = {name: i for i, name in enumerate(names)}
            missing = set(self.joint_names) - index.keys()
            if missing:
                raise ValueError(f"RobotState is missing leg joints: {sorted(missing)}")
            self._joint_indices[names] = torch.tensor(
                [index[name] for name in self.joint_names], device=self.device)
        ids = self._joint_indices[names]
        q = robot.joints.position.to(self.device).index_select(1, ids)
        dq = robot.joints.velocity.to(self.device).index_select(1, ids)
        if q.shape != (self.num_envs, 12) or dq.shape != q.shape:
            raise ValueError("Walking feedback has the wrong parallel-environment count")
        command = command.clamp(-self.max_command, self.max_command)
        return self._compute_targets(q, dq, robot.quaternion.to(self.device),
                           robot.angular_velocity.to(self.device), command)


    def capture_state(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        p = self
        return {"hidden": p.hidden_state.transpose(0,1)[ids].clone(),
                "cell": p.cell_state.transpose(0,1)[ids].clone(),
                "action": p.previous_action[ids].clone(), "elapsed": p.elapsed_time[ids].clone()}

    def restore_state(self, state, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        p = self
        p.hidden_state[:,ids] = state["hidden"].transpose(0,1)
        p.cell_state[:,ids] = state["cell"].transpose(0,1)
        p.previous_action[ids] = state["action"]
        p.elapsed_time[ids] = state["elapsed"]
