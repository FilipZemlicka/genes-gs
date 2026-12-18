"""Torch/GPU multi-agent adapter for ChairmanEnv and skrl 2.1.1.

Six agents control disjoint parts of one robot. Actions in this adapter are
unbounded Gaussian latent variables; tanh maps them to physical joint/command
limits. IPPO stores the original latent actions, so its likelihood ratios match
what was sampled (no post-sampling clipping).
"""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
from skrl.envs.wrappers.torch import MultiAgentEnvWrapper

from env.chairman_env import ChairmanEnv
from policy.layout import ACTION_GROUPS, observation_fields, observation_indices


class ChairmanEnvSK(MultiAgentEnvWrapper):
    core_type = ChairmanEnv

    def __init__(self, scenario, policy_config, *, environment=None, debug=False,
                 debug_command=(.3, 0., 0.), debug_joint_positions=None, **env_options):
        if type(debug) is not bool:
            raise ValueError('debug must be boolean')
        if set(policy_config.get('policies', {})) != set(ACTION_GROUPS):
            raise ValueError('ChairmanEnvSK requires exactly the six Chairman policies')
        core = environment if environment is not None else self.core_type(
            scenario, observation_fields=observation_fields(policy_config),
            reward_config=policy_config, **env_options)
        super().__init__(core)
        try:
            self.core = core
            self.debug = debug
            self.debug_command = debug_command
            self.debug_joint_positions = deepcopy(debug_joint_positions or {})
            self.policy_config = deepcopy(policy_config)
            self._possible_agents = list(ACTION_GROUPS)
            if environment is not None:
                core.configure_rewards(policy_config)
            self.action_indices, self.actor_indices, self.critic_indices = {}, {}, {}
            self._action_spaces, self._observation_spaces, self._state_spaces = {}, {}, {}
            self.physical_action_spaces = {}
            owned = []
            for name, joint_names in ACTION_GROUPS.items():
                settings = {**policy_config.get('defaults', {}), **policy_config['policies'][name]}
                ids = [core.action_names.index(joint) for joint in joint_names]
                owned.extend(ids)
                self.action_indices[name] = torch.tensor(ids, device=self.device)
                actor = observation_indices(core, name, settings['observations'])
                critic = observation_indices(core, name, settings.get('critic_observations', settings['observations']))
                self.actor_indices[name], self.critic_indices[name] = actor, critic
                self._observation_spaces[name] = gym.spaces.Box(-np.inf, np.inf, (len(actor),), np.float32)
                self._state_spaces[name] = gym.spaces.Box(-np.inf, np.inf, (len(critic),), np.float32)
                self._action_spaces[name] = gym.spaces.Box(-np.inf, np.inf, (len(ids),), np.float32)
                lower, upper = core.action_space.low[ids], core.action_space.high[ids]
                if not (torch.isfinite(lower).all() and torch.isfinite(upper).all() and (lower < upper).all()):
                    raise ValueError(f'{name}: physical action bounds must be finite and ordered')
                self.physical_action_spaces[name] = gym.spaces.Box(
                    lower.cpu().numpy(), upper.cpu().numpy(), dtype=np.float32)
            if sorted(owned) != list(range(core.num_actions)):
                raise ValueError('Six action groups must cover every physical action exactly once')
            self._action_order = torch.argsort(torch.tensor(owned, device=self.device))
            self._action_centers = (core.action_space.high + core.action_space.low) / 2
            self._action_scales = (core.action_space.high - core.action_space.low) / 2
            self._last_flat_observation = core.get_observations()
            robot = scenario.robot
            initial = dict(zip(robot.joint_names or core.state.robot.joints.names,
                               robot.initial_joint_positions))
            joints = core.state.robot.joints
            self._debug_initial_actions = self._last_flat_observation.new_zeros(core.num_actions)
            for i, name in enumerate(core.action_names[:-3]):
                self._debug_initial_actions[i] = (initial[name] if name in initial else
                                                   joints.position[0, joints.names.index(name)])
            if debug:
                self.debug_actions()  # Fail before stepping on invalid targets/commands.
        except BaseException:
            if environment is None:
                core.close()
            raise

    @property
    def possible_agents(self):
        return self._possible_agents

    @property
    def agents(self):
        return self._possible_agents

    @property
    def observation_spaces(self):
        return self._observation_spaces

    @property
    def state_spaces(self):
        return self._state_spaces

    @property
    def action_spaces(self):
        return self._action_spaces

    def split_observations(self, flat):
        return {name: flat.index_select(1, ids) for name, ids in self.actor_indices.items()}

    def split_states(self, flat):
        # Each independent critic may have a different local input selection.
        return {name: flat.index_select(1, ids) for name, ids in self.critic_indices.items()}

    def state(self):
        return self.split_states(self._last_flat_observation)

    def combine_actions(self, actions):
        if set(actions) != set(self.possible_agents):
            raise ValueError('Expected one action tensor for each of the six policies')
        parts = []
        for name, ids in self.action_indices.items():
            value = torch.as_tensor(actions[name], device=self.device, dtype=self._last_flat_observation.dtype)
            if value.shape != (self.num_envs, len(ids)):
                raise ValueError(f'{name}: expected latent actions [{self.num_envs}, {len(ids)}]')
            parts.append(value)
        latent = torch.cat(parts, dim=-1).index_select(1, self._action_order)
        if not torch.isfinite(latent).all():
            raise ValueError('Expected finite latent actions')
        return self._action_centers + self._action_scales * latent.tanh()

    @torch.no_grad()
    def debug_actions(self, joint_positions=None, command=None):
        """Physical [N, 34] actions: initial upper-body pose + walking command.

        joint_positions overrides named upper-body joints in radians; unspecified
        joints retain RobotConfig.initial_joint_positions. command is robot-frame
        [vx, vy, yaw_rate] in m/s, m/s, rad/s (or a per-env [N, 3] tensor).
        Legs remain controlled by the existing walking controller.
        Arguments override the defaults supplied at construction for this call.
        """
        actions = self._debug_initial_actions.expand(self.num_envs, -1).clone()
        positions = self.debug_joint_positions if joint_positions is None else joint_positions
        if not isinstance(positions, dict):
            raise ValueError('debug joint_positions must map upper-body joint names to positions')
        for name, value in positions.items():
            if name not in self.core.action_names[:-3]:
                raise ValueError(f'Unknown upper-body debug joint: {name}; legs are controlled by walking')
            actions[:, self.core.action_names.index(name)] = torch.as_tensor(
                value, device=self.device, dtype=actions.dtype)
        velocity = torch.as_tensor(self.debug_command if command is None else command,
                                   device=self.device, dtype=actions.dtype)
        if velocity.shape not in ((3,), (self.num_envs, 3)):
            raise ValueError('debug command must have shape [3] or [num_envs, 3]')
        actions[:, -3:] = velocity
        if not torch.isfinite(actions).all():
            raise ValueError('debug actions must be finite')
        if ((actions < self.core.action_space.low) | (actions > self.core.action_space.high)).any():
            raise ValueError('debug actions exceed joint or walking command limits')
        return actions

    @torch.no_grad()
    def reset(self, **kwargs):
        flat, rewards = self.core.reset(**kwargs)
        self._last_flat_observation = flat
        return self.split_observations(flat), {'reset_rewards': rewards}

    @torch.no_grad()
    def step(self, actions):
        # Debug actions already contain physical targets, without Gaussian/tanh conversion.
        flat, rewards = self.core.step(actions if self.debug else self.combine_actions(actions))
        self._last_flat_observation = flat
        info = dict(self.core.last_step_info)
        terminal = info['terminal_observation']
        if terminal is not None:
            info['terminal_observations'] = self.split_observations(terminal)
            info['terminal_states'] = self.split_states(terminal)
        terminated = {name: info['terminated'][:, None] for name in self.possible_agents}
        truncated = {name: info['truncated'][:, None] for name in self.possible_agents}
        return (self.split_observations(flat), {name: rewards[name][:, None] for name in self.possible_agents},
                terminated, truncated, info)

    def bootstrap_inputs(self, observations, states, infos):
        """Critics see pre-reset terminal inputs; actors keep post-reset inputs."""
        if 'terminal_observations' not in infos:
            return observations, states
        done = infos['done'][:, None]
        return (
            {name: torch.where(done, infos['terminal_observations'][name], observations[name])
             for name in self.possible_agents},
            {name: torch.where(done, infos['terminal_states'][name], states[name])
             for name in self.possible_agents},
        )

    def render(self, *args, **kwargs):
        # Genesis updates its interactive viewer during physics stepping.
        return None

    def close(self):
        self.core.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
