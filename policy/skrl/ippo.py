"""Lifecycle around skrl.IPPO: no local PPO loss, GAE or optimizer implementation."""
from copy import deepcopy
from math import isfinite
from pathlib import Path

import skrl
import torch
from skrl.memories.torch import RandomMemory
from skrl.multi_agents.torch.ippo import IPPO

from policy.skrl.models import GaussianActor, ValueCritic


CHECKPOINT_KIND = 'chairman_skrl_ippo'


def checkpoint_metadata(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    metadata = payload.get('_genes_gs', {})
    if metadata.get('kind') != CHECKPOINT_KIND or metadata.get('schema') != 1:
        raise ValueError(f'Not a Chairman skrl IPPO checkpoint: {path}')
    return metadata


class SkrlIPPO:
    def __init__(self, env, policy_config, *, rollout_steps=32, training=True):
        if policy_config.get('name') != 'skrl_ippo':
            raise ValueError('Expected policy.name: skrl_ippo')
        if type(rollout_steps) is not int or rollout_steps < 2:
            raise ValueError('rollout_steps must be an integer >= 2')
        self.env = env
        self.config = deepcopy(policy_config)
        self.rollout_steps = rollout_steps
        self.device = env.device
        self.env_steps = self.timesteps = self.updates = 0
        self.training_available = training
        self.settings = {name: {**policy_config['defaults'], **policy_config['policies'][name]}
                         for name in env.possible_agents}
        parameters = deepcopy(policy_config['ippo'])
        # Model-specific overrides use the same public names as IPPO_CFG.
        for key in tuple(parameters):
            if key in ('mixed_precision', 'time_limit_bootstrap'):
                continue
            if any(key in settings for settings in self.settings.values()):
                base = parameters[key]
                parameters[key] = {name: settings.get(key, base[name] if isinstance(base, dict) else base)
                                   for name, settings in self.settings.items()}
        # skrl 2.1.1 treats even empty kwargs dictionaries as per-agent maps.
        for key in ('learning_rate_scheduler_kwargs', 'observation_preprocessor_kwargs',
                    'state_preprocessor_kwargs', 'value_preprocessor_kwargs'):
            value = parameters.get(key, {})
            if not set(env.possible_agents) <= set(value):
                parameters[key] = {name: deepcopy(value) for name in env.possible_agents}
        if parameters.get('time_limit_bootstrap') is not True:
            raise ValueError('time_limit_bootstrap must be true to isolate auto-reset episodes')
        if 'rollouts' in parameters or 'experiment' in parameters:
            raise ValueError('Use training.rollout_steps; checkpoint/logging is managed by main_skrl')
        for name in env.possible_agents:
            for key in ('learning_epochs', 'mini_batches'):
                value = parameters[key][name] if isinstance(parameters[key], dict) else parameters[key]
                if type(value) is not int or value < 1:
                    raise ValueError(f'{name}.{key} must be a positive integer')
                if key == 'mini_batches' and training:
                    samples = rollout_steps * env.num_envs
                    if value > samples or samples % value:
                        raise ValueError(f'{name}: rollout_steps * num_envs must be divisible by mini_batches')
            for key in ('learning_rate', 'grad_norm_clip', 'ratio_clip'):
                value = parameters[key][name] if isinstance(parameters[key], dict) else parameters[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                    raise ValueError(f'{name}.{key} must be finite and positive')
            for key in ('discount_factor', 'gae_lambda'):
                value = parameters[key][name] if isinstance(parameters[key], dict) else parameters[key]
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f'{name}.{key} must lie in [0, 1]')
        model_sets = {
            name: {
                'policy': GaussianActor(env.observation_spaces[name], env.state_spaces[name],
                                        env.action_spaces[name], env.device, settings),
                'value': ValueCritic(env.observation_spaces[name], env.state_spaces[name],
                                     env.action_spaces[name], env.device, settings),
            } for name, settings in self.settings.items()
        }
        memories = ({name: RandomMemory(memory_size=rollout_steps, num_envs=env.num_envs, device=env.device)
                     for name in env.possible_agents} if training else None)
        self.agent = IPPO(
            possible_agents=env.possible_agents, models=model_sets, memories=memories,
            observation_spaces=env.observation_spaces, state_spaces=env.state_spaces,
            action_spaces=env.action_spaces, device=env.device,
            cfg={**parameters, 'rollouts': rollout_steps,
                 'experiment': {'write_interval': 0, 'checkpoint_interval': 0, 'wandb': False}},
        )
        self.agent.init()
        self.agent.enable_training_mode(training)
        self.models = self.agent.policies
        self.signature = {
            'actions': tuple(env.core.action_names),
            'observations': {name: ids.tolist() for name, ids in env.actor_indices.items()},
            'critics': {name: ids.tolist() for name, ids in env.critic_indices.items()},
            'slices': {name: (span.start, span.stop) for name, span in env.core.observation_slices.items()},
            'bounds': {name: (space.low.tolist(), space.high.tolist())
                       for name, space in env.physical_action_spaces.items()},
        }

    @torch.no_grad()
    def act(self, flat_observations, deterministic=True):
        """Physical [N, 34] action API shared with evaluation/video helpers."""
        if self.env.debug:
            return self.env.debug_actions(), {}
        observations = self.env.split_observations(flat_observations)
        states = self.env.split_states(flat_observations)
        if deterministic:
            actions = {name: model.compute({'observations': observations[name], 'states': states[name]})[0]
                       for name, model in self.models.items()}
        else:
            actions, _ = self.agent.act(observations, states, timestep=self.timesteps, timesteps=self.timesteps + 1)
        return self.env.combine_actions(actions), {}

    def train_iteration(self, *, on_step=None, diagnostics=None):
        if not self.training_available:
            raise RuntimeError('This policy was constructed without training memories')
        if not self.env.core.auto_reset:
            raise ValueError('Training requires auto_reset=True')
        debug = self.env.debug
        self.agent.enable_training_mode(not debug)
        flat = self.env.core.get_observations()
        observations, states = self.env.split_observations(flat), self.env.split_states(flat)
        reward_sums = {name: 0. for name in self.models}
        stop = self.timesteps + self.rollout_steps
        for _ in range(self.rollout_steps):
            timestep = self.timesteps
            if not debug:
                self.agent.pre_interaction(timestep=timestep, timesteps=stop)
            with torch.no_grad():
                if debug:
                    actions = self.env.debug_actions()
                else:
                    actions, _ = self.agent.act(observations, states, timestep=timestep, timesteps=stop)
                next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
                if on_step is not None:
                    on_step()
                next_states = self.env.state()
                # skrl adds truncation bootstraps in-place: retain the environment's
                # original rewards for reporting and for other consumers.
                if not debug:
                    bootstrap_obs, bootstrap_states = self.env.bootstrap_inputs(next_obs, next_states, infos)
                    self.agent.record_transition(
                        observations=observations, states=states, actions=actions,
                        rewards={name: value.clone() for name, value in rewards.items()},
                        next_observations=bootstrap_obs, next_states=bootstrap_states,
                        terminated=terminated, truncated=truncated, infos=infos,
                        timestep=timestep, timesteps=stop,
                    )
                for name, value in rewards.items():
                    reward_sums[name] += value.mean()
            # skrl performs all six gradient updates here at the rollout boundary.
            if not debug:
                self.agent.post_interaction(timestep=timestep, timesteps=stop)
            observations, states = next_obs, next_states
            self.timesteps += 1
            self.env_steps += self.env.num_envs
        metrics = {name: {'reward_mean': float(reward_sums[name] / self.rollout_steps)} for name in self.models}
        if not debug:
            self.updates += 1
            for name in self.models:
                metrics[name].update(
                    policy_loss=float(self.agent.tracking_data[f'Loss / Policy loss ({name})'][-1]),
                    value_loss=float(self.agent.tracking_data[f'Loss / Value loss ({name})'][-1]))
                if diagnostics is not None:
                    diagnostics[f'policies/{name}/learning_rate'] = self.agent.optimizers[name].param_groups[0]['lr']
                    for label, tag in (('latent_action_std', 'Policy / Standard deviation'),
                                       ('entropy_loss', 'Loss / Entropy loss')):
                        values = self.agent.tracking_data.get(f'{tag} ({name})')
                        if values:
                            diagnostics[f'policies/{name}/{label}'] = float(values[-1])
        self.agent.tracking_data.clear()
        if not all(isfinite(value) for values in metrics.values() for value in values.values()):
            raise RuntimeError('Nonfinite skrl training metrics')
        return metrics

    def save(self, path, *, distributed_rng_states=None):
        """Native skrl module dictionaries plus versioned run metadata, atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        self.agent.save(str(temporary))
        payload = torch.load(temporary, map_location='cpu', weights_only=True)
        payload['_genes_gs'] = {
            'kind': CHECKPOINT_KIND, 'schema': 1, 'skrl_version': str(skrl.__version__),
            'policy_config': self.config, 'signature': self.signature,
            'rollout_steps': self.rollout_steps, 'updates': self.updates,
            'timesteps': self.timesteps, 'env_steps': self.env_steps,
            'scaler': self.agent.scaler.state_dict(), 'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_states': [],
        }
        if distributed_rng_states is not None:
            payload['_genes_gs']['distributed_rng_states'] = distributed_rng_states
        if self.device.type == 'cuda':
            payload['_genes_gs']['cuda_rng_states'] = (
                [distributed_rng_states[0]['cuda']] if distributed_rng_states is not None else torch.cuda.get_rng_state_all())
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path, *, training=False, restore_rng=True):
        metadata = checkpoint_metadata(path)
        if metadata['signature'] != self.signature or metadata['policy_config'] != self.config:
            raise ValueError('Checkpoint policy configuration, observations or action bounds do not match')
        if metadata['skrl_version'] != str(skrl.__version__):
            raise ValueError('Checkpoint skrl version differs from the installed version')
        if training and (not self.training_available or metadata['rollout_steps'] != self.rollout_steps):
            raise ValueError('Resume requires training memories and the saved rollout_steps')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        for name in self.models:
            if name not in payload or not {'policy', 'value', 'optimizer'} <= payload[name].keys():
                raise ValueError(f'Checkpoint is missing skrl modules for {name}')
        self.agent.load(str(path))
        self.env_steps, self.timesteps, self.updates = (
            metadata['env_steps'], metadata['timesteps'], metadata['updates'])
        if training:
            self.agent.scaler.load_state_dict(metadata['scaler'])
        if training and restore_rng:
            torch.set_rng_state(metadata['torch_rng_state'])
            if self.device.type == 'cuda' and metadata['cuda_rng_states']:
                torch.cuda.set_rng_state_all(metadata['cuda_rng_states'])
        self.agent.enable_training_mode(training)
