"""Convert body-frame [vx, vy, yaw_rate] commands to 12 G1 leg angles.

The existing motion.pt is a TorchScript locomotion model trained at 50 Hz.
Legacy evaluation also supports its original 20 Hz inference cadence; the gait
phase advances by that actual control period, matching the historical wrapper.
Keep one WalkingController per vector environment so its recurrent memory is
preserved between steps. Reset that memory when the corresponding world resets.
"""
from __future__ import annotations

from math import isclose
from pathlib import Path
import torch

from core.state import RobotState
from data.robot.g1.locomotion import G1LocomotionPolicy
from data.robot.g1.spec import LEG_JOINT_NAMES


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "data/robot/g1/policies/motion.pt"


class WalkingController:
    joint_names = LEG_JOINT_NAMES
    command_names = ("vx", "vy", "yaw_rate")

    def __init__(self, num_envs: int, device, checkpoint=DEFAULT_CHECKPOINT, control_dt=0.02):
        if not any(isclose(control_dt, period, abs_tol=1e-8) for period in (.02,.05)):
            raise ValueError("motion.pt supports 50 Hz (0.02 s) or legacy 20 Hz (0.05 s) control")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.policy = G1LocomotionPolicy(checkpoint, num_envs, self.device, control_dt)
        self.max_command = self.policy.max_command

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
        index = {name: i for i, name in enumerate(robot.joints.names)}
        missing = set(self.joint_names) - index.keys()
        if missing:
            raise ValueError(f"RobotState is missing leg joints: {sorted(missing)}")
        ids = torch.tensor([index[name] for name in self.joint_names], device=self.device)
        q = robot.joints.position.to(self.device).index_select(1, ids)
        dq = robot.joints.velocity.to(self.device).index_select(1, ids)
        if q.shape != (self.num_envs, 12) or dq.shape != q.shape:
            raise ValueError("Walking feedback has the wrong parallel-environment count")
        command = command.clamp(-self.max_command, self.max_command)
        return self.policy(q, dq, robot.quaternion.to(self.device),
                           robot.angular_velocity.to(self.device), command)

    def reset(self, env_ids=None):
        """Clear recurrent memory and gait phase for all or selected worlds."""
        ids = None if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.policy.reset(ids)

    def capture_state(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        p = self.policy
        return {"hidden": p.hidden_state.transpose(0,1)[ids].clone(),
                "cell": p.cell_state.transpose(0,1)[ids].clone(),
                "action": p.previous_action[ids].clone(), "elapsed": p.elapsed_time[ids].clone()}

    def restore_state(self, state, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        p = self.policy
        p.hidden_state[:,ids] = state["hidden"].transpose(0,1)
        p.cell_state[:,ids] = state["cell"].transpose(0,1)
        p.previous_action[ids] = state["action"]
        p.elapsed_time[ids] = state["elapsed"]
