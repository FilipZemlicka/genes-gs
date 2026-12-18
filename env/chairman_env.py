"""Training environment built around Scenario, SceneState and Genesis.

    env = ChairmanEnv(scenario)
    obs, rewards = env.reset()          # zero rewards, one [num_envs] tensor per policy
    obs, rewards = env.step(network_output)

Actions: 31 absolute upper-body/waist/finger angles followed by body-frame
vx, vy [m/s] and yaw_rate [rad/s]. The walking model supplies the 12 leg angles.
Stage checkers/timeouts and reset curriculum run after each control step.
Task rewards are evaluated by the configured RewardManager from the completed-step snapshot.
The space descriptors below are Torch descriptors, not Gymnasium objects.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from math import isfinite
import torch

from core import Scenario, SceneState
from configs.g1 import G1_JOINT_NAMES, LEG_JOINT_NAMES, UPPER_JOINT_NAMES
from utils.augmentation import GaussianNoise
from utils.urdf import read_joint_limits
from utils.modules import integration
from utils.walk import DEFAULT_CHECKPOINT, WalkingController
from utils.checker import StageChecker, check
from utils.reset_curiculum import StageResetCurriculum, reset as reset_with_curriculum
from utils.rewards import RewardManager


@dataclass(frozen=True)
class ContinuousSpace:
    """Per-world bounds; samples have an explicit leading batch dimension."""
    shape: tuple[int, ...]
    low: torch.Tensor
    high: torch.Tensor

    def sample(self, num_envs=1, *, generator=None):
        if not torch.isfinite(self.low).all() or not torch.isfinite(self.high).all():
            raise ValueError("Cannot sample an unbounded observation space")
        random = torch.rand((num_envs, *self.shape), device=self.low.device, generator=generator)
        return self.low + random * (self.high-self.low)


DEFAULT_OBSERVATIONS = (
    "base_linear_velocity",    # 3, body frame, m/s
    "base_angular_velocity",   # 3, body frame, rad/s
    "projected_gravity",       # 3, body frame
    "base_height",             # 1, metres
    "joint_position",          # 43, G1_JOINT_NAMES order, radians
    "joint_velocity",          # 43, G1_JOINT_NAMES order, rad/s
    "chair_position",          # 3, movable chair link relative to robot, body frame
    "chair_heading",           # 2, sin/cos of relative yaw
    "right_hand_position",     # 3, relative to robot base, body frame
    "previous_action",         # 34, last applied upper-body targets and walking command
)


class ChairmanEnv:
    def __init__(self, scenario: Scenario, *, motion_checkpoint=DEFAULT_CHECKPOINT,
                 decimation=4, observation_fields=DEFAULT_OBSERVATIONS,
                 chair_name="chair", chair_link="base_link",
                 hand_link="right_hand_palm_link", simulation=None, walker=None, auto_reset=True,
                 reward_config=None, action_rate_limits=None, observation_noise=None, action_noise=None):
        if type(decimation) is not int or decimation < 1:
            raise ValueError("decimation must be a positive integer")
        if type(auto_reset) is not bool:
            raise ValueError("auto_reset must be boolean")
        if action_rate_limits is not None and (
            not isinstance(action_rate_limits, (tuple, list)) or len(action_rate_limits) != 4
            or any(type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
                   for rate in action_rate_limits)
        ):
            raise ValueError("action_rate_limits must contain four positive finite rates for upper joints, vx, vy and yaw")
        self.scenario = scenario
        self.auto_reset = auto_reset
        self.include_contacts = False
        self.include_link_inertials = False
        self.include_reward_joint_targets = False
        self.num_envs = scenario.num_envs
        self.decimation = decimation
        self.control_dt = scenario.dt * decimation
        if all(abs(self.control_dt-period) > 1e-8 for period in (.02,.05)):
            raise ValueError("Walking supports 50 Hz (0.02 s) or legacy 20 Hz (0.05 s) control")
        self.observation_fields = tuple(observation_fields)
        if not self.observation_fields or len(set(self.observation_fields)) != len(self.observation_fields):
            raise ValueError("observation_fields must be nonempty and unique")
        self.chair_name, self.chair_link, self.hand_link = chair_name, chair_link, hand_link
        self._owns_sim = simulation is None
        self.sim = integration("genesis/genesis.py").Genesis(scenario) if simulation is None else simulation
        try:
            self.device = self.sim.device
            self.state = self.sim.get_state()
            names = self.state.robot.joints.names
            if set(names) != set(G1_JOINT_NAMES):
                raise ValueError("ChairmanEnv requires the 43 G1 joints including hands")
            index = {name: i for i, name in enumerate(names)}
            self._g1_indices = self._indices(index, G1_JOINT_NAMES)
            self._leg_indices = self._indices(index, LEG_JOINT_NAMES)
            self._upper_indices = self._indices(index, UPPER_JOINT_NAMES)
            self.action_names = UPPER_JOINT_NAMES + ("vx", "vy", "yaw_rate")
            self.num_actions = len(self.action_names)
            self.walker = walker if walker is not None else WalkingController(
                self.num_envs, self.device, checkpoint=motion_checkpoint, control_dt=self.control_dt)
            if scenario.robot.joint_lower_limits is not None:
                parameter_names = scenario.robot.joint_names or names
                lower_by_name = dict(zip(parameter_names, scenario.robot.joint_values(
                    scenario.robot.joint_lower_limits, parameter_names, "joint_lower_limits")))
                upper_by_name = dict(zip(parameter_names, scenario.robot.joint_values(
                    scenario.robot.joint_upper_limits, parameter_names, "joint_upper_limits")))
                lower = tuple(lower_by_name[name] for name in G1_JOINT_NAMES)
                upper = tuple(upper_by_name[name] for name in G1_JOINT_NAMES)
            else:
                lower, upper = read_joint_limits(scenario.resolve_path(scenario.robot.file), G1_JOINT_NAMES)
            max_command = self.walker.max_command.to(self.device)
            low = torch.cat((torch.tensor(lower[12:], device=self.device), -max_command))
            high = torch.cat((torch.tensor(upper[12:], device=self.device), max_command))
            self.action_space = ContinuousSpace((self.num_actions,), low, high)
            self._action_noise = GaussianNoise({
                "upper_joints": slice(0, len(UPPER_JOINT_NAMES)),
                **{name: slice(i, i + 1) for i, name in enumerate(self.action_names[-3:], len(UPPER_JOINT_NAMES))},
            }, low, action_noise)
            self._max_action_delta = None
            if action_rate_limits is not None:
                upper_rate, *command_rates = action_rate_limits
                self._max_action_delta = low.new_tensor(
                    [upper_rate] * len(UPPER_JOINT_NAMES) + command_rates) * self.control_dt
            self.previous_action = low.new_empty((self.num_envs, self.num_actions))
            self.last_joint_targets = torch.empty_like(self.state.robot.joints.position)
            self.reset_action_history(slice(None), self.state.robot.joints.position)
            self.episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.reset_generation = torch.zeros_like(self.episode_steps)
            self.checker = StageChecker(scenario,self.device,control_dt=self.control_dt)
            self.curriculum = StageResetCurriculum(scenario,self.state)
            self.last_step_info = {}
            values = self._observation_values()
            self.observation_slices = {}
            offset = 0
            for field in self.observation_fields:
                if field not in values:
                    raise ValueError(f"Unknown observation field: {field}")
                width = values[field].shape[1]
                self.observation_slices[field] = slice(offset, offset+width)
                offset += width
            self.num_observations = offset
            self._observation_noise = GaussianNoise(self.observation_slices, low, observation_noise)
            self.observation_space = ContinuousSpace(
                (offset,), torch.full((offset,), -torch.inf, device=self.device),
                torch.full((offset,), torch.inf, device=self.device))
            self.configure_rewards(reward_config)
        except BaseException:
            if self._owns_sim:
                self.sim.close()
            raise

    def _indices(self, index, names):
        return torch.tensor([index[name] for name in names], device=self.device)

    def configure_rewards(self, config=None):
        """Own reward evaluation and enable only the physics data it needs."""
        if config is None:
            config = {"policies": {name: {} for name in (
                "waist", "right_arm", "left_arm", "right_fingers", "left_fingers", "walking")}}
        module = importlib.import_module(f"task.{self.scenario.task_name}.rewards")
        manager = RewardManager(config, self.scenario.num_stages, self.device, task_module=module)
        self.reward_manager = manager
        self.include_contacts = manager.requires_contacts
        self.include_reward_joint_targets = manager.requires_joint_targets
        self.include_link_inertials = manager.requires_link_inertials
        self.rewards = self._zero_rewards()
        self.last_step_info = {}

    def _zero_rewards(self):
        return {name: self.state.robot.position.new_zeros(self.num_envs)
                for name in self.reward_manager.weights}

    @torch.no_grad()
    def reset(self, scene: SceneState | None = None, *, env_ids=None, stage0_only=False
              ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        self.checker.invalidate()
        reset_with_curriculum(self,ids,scene=scene,stage0_only=stage0_only)
        self.last_step_info = {}
        self.reward_manager.reset(ids.long())
        self.rewards = self._zero_rewards()
        return self.get_observations(), self.rewards

    def walk(self, command: torch.Tensor) -> torch.Tensor:
        """Body-frame [vx, vy, yaw_rate] -> 12 leg joint angles."""
        return self.walker.walk(command, self.state.robot)

    def reset_action_history(self, env_ids, joint_targets):
        """Start a fresh command from the reset pose and zero walking command."""
        self.last_joint_targets[env_ids] = joint_targets
        self.previous_action[env_ids] = 0
        if self._max_action_delta is not None:
            upper = joint_targets.index_select(1, self._upper_indices)
            self.previous_action[env_ids, :-3] = upper.clamp(
                self.action_space.low[:-3], self.action_space.high[:-3])

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        expected = (self.num_envs, self.num_actions)
        if actions.shape != expected or not torch.isfinite(actions).all():
            raise ValueError(f"Network output must be finite with shape {expected}")
        actions = self._action_noise(actions)
        actions = torch.maximum(torch.minimum(actions, self.action_space.high), self.action_space.low)
        previous_actions = self.previous_action.clone()
        if self._max_action_delta is not None:
            actions = actions.clamp(previous_actions - self._max_action_delta,
                                    previous_actions + self._max_action_delta)
        reward_previous_state = self.state
        reward_generation = self.reset_generation.clone()
        previous_joint_targets = self.last_joint_targets.clone() if self.include_reward_joint_targets else None

        # One walking inference per policy action. Hold targets over physics substeps.
        leg_targets = self.walk(actions[:, 31:])
        targets = self.state.robot.joints.position.clone()
        targets[:, self._leg_indices] = leg_targets
        targets[:, self._upper_indices] = actions[:, :31]
        self.sim.set_targets(targets)
        for _ in range(self.decimation):
            self.sim.step()
        self.state = self.sim.get_state(include_contacts=self.include_contacts,
                                        include_link_inertials=self.include_link_inertials)
        self.previous_action.copy_(actions)
        self.last_joint_targets.copy_(targets)
        self.episode_steps += 1

        reward_state = self.state
        self.checker.invalidate()
        check(self)
        # Preserve one completed step for rewards; auto-reset must not change its inputs.
        self.last_step_info.update(reward_state=reward_state, actions=actions,
                                   previous_actions=previous_actions,
                                   reward_previous_state=reward_previous_state,
                                   reward_generation=reward_generation)
        if previous_joint_targets is not None:
            self.last_step_info.update(previous_joint_targets=previous_joint_targets,joint_targets=targets)

        self.rewards = self.reward_manager(self)
        return self.get_observations(), self.rewards

    def capture_snapshot(self, env_ids):
        result = {"physics/"+key:value for key,value in self.sim.capture_snapshot(env_ids).items()}
        result.update({"walking/"+key:value for key,value in self.walker.capture_state(env_ids).items()})
        result["previous_action"] = self.previous_action[env_ids].clone()
        result["joint_targets"] = self.last_joint_targets[env_ids].clone()
        return result

    def restore_snapshot(self, snapshot, env_ids, *, refresh_state=True):
        self.sim.restore_snapshot({key.removeprefix("physics/"):value for key,value in snapshot.items()
                                   if key.startswith("physics/")},env_ids)
        self.walker.restore_state({key.removeprefix("walking/"):value for key,value in snapshot.items()
                                   if key.startswith("walking/")},env_ids)
        self.previous_action[env_ids] = snapshot["previous_action"]
        self.last_joint_targets[env_ids] = snapshot["joint_targets"]
        self.episode_steps[env_ids] = 0
        if refresh_state:
            self.state = self.sim.get_state()

    @staticmethod
    def _yaw(quaternion):
        w, x, y, z = quaternion.unbind(-1)
        return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    def _observation_values(self):
        robot = self.state.robot
        chair = self.state.assets[self.chair_name]
        chair_index = chair.links.names.index(self.chair_link)
        hand_index = robot.links.names.index(self.hand_link)
        chair_position = chair.links.position[:, chair_index]
        chair_quaternion = chair.links.quaternion[:, chair_index]
        heading = self._yaw(chair_quaternion)-self._yaw(robot.quaternion)
        to_body = WalkingController.rotate_world_to_body
        values = {
            "base_linear_velocity": to_body(robot.quaternion, robot.linear_velocity),
            "base_angular_velocity": to_body(robot.quaternion, robot.angular_velocity),
            "projected_gravity": WalkingController.projected_gravity(robot.quaternion),
            "base_height": robot.position[:, 2:3],
            "joint_position": robot.joints.position.index_select(1, self._g1_indices),
            "joint_velocity": robot.joints.velocity.index_select(1, self._g1_indices),
            "chair_position": to_body(robot.quaternion, chair_position-robot.position),
            "chair_heading": torch.stack((heading.sin(), heading.cos()), dim=-1),
            "right_hand_position": to_body(robot.quaternion, robot.links.position[:, hand_index]-robot.position),
            "previous_action": self.previous_action,
        }
        if "stage" in self.observation_fields:
            values["stage"] = torch.nn.functional.one_hot(self.state.stage,self.scenario.num_stages).float()
        if "left_hand_position" in self.observation_fields:
            left_index = robot.links.names.index("left_hand_palm_link")
            values["left_hand_position"] = to_body(robot.quaternion, robot.links.position[:, left_index]-robot.position)
        return values

    def get_observations(self) -> torch.Tensor:
        values = self._observation_values()
        return self._observation_noise(torch.cat([values[field] for field in self.observation_fields], dim=-1))

    def get_state(self, *, render_cameras=False, include_contacts=None,
                  include_link_inertials=None) -> SceneState:
        contacts = self.include_contacts if include_contacts is None else include_contacts
        inertials = self.include_link_inertials if include_link_inertials is None else include_link_inertials
        return self.sim.get_state(render_cameras=render_cameras, include_contacts=contacts,
                                  include_link_inertials=inertials)

    def close(self):
        if self._owns_sim:
            self.sim.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
