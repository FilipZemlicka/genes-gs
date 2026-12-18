"""PPO for a shared Chairman actor with independent advantages per reward."""
from copy import deepcopy
from math import isfinite
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from policy.ppo.ppo import compute_gae
from .models import SharedActorCritic


CHECKPOINT_KIND = "chairman_share"


def _checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("_genes_gs", {})
    if metadata.get("kind") != CHECKPOINT_KIND or metadata.get("schema") != 1:
        raise ValueError(f"Not a shared Chairman teacher checkpoint: {path}")
    return payload


def checkpoint_metadata(path):
    return _checkpoint(path)["_genes_gs"]


class SharedPPO:
    def __init__(self, env, policy_config, *, rollout_steps=32, training=True):
        self.env = env
        self.config = deepcopy(policy_config)
        self.settings = self.config["ppo"]
        self.rollout_steps = rollout_steps
        self.training_available = training
        self.device = env.device
        self.env_steps = self.timesteps = self.updates = 0
        self.names = tuple(env.possible_agents)
        self.action_sizes = tuple(len(env.action_indices[name]) for name in self.names)
        if training and rollout_steps * env.num_envs % self.settings["mini_batches"]:
            raise ValueError("rollout_steps × environments per GPU must be divisible by policy.ppo.mini_batches")
        if training and not env.core.auto_reset:
            raise ValueError("Shared PPO training requires auto_reset=True")
        self.network = SharedActorCritic(env.core.num_observations, dict(zip(self.names, self.action_sizes)),
                                         policy_config).to(self.device)
        self.network.train(training).requires_grad_(training)
        self.models = self.network.heads
        self.train_network = self.network
        if training and torch.distributed.is_initialized():
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.train_network = DistributedDataParallel(self.network, device_ids=device_ids)
        if training:
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.settings["learning_rate"])
        core = env.core
        self.signature = {
            "actions": tuple(core.action_names),
            "bounds": (core.action_space.low.tolist(), core.action_space.high.tolist()),
            "observations": {name: (span.start, span.stop) for name, span in core.observation_slices.items()},
            "control_dt": core.control_dt,
        }

    def _physical_actions(self, latent):
        return self.env.combine_actions(dict(zip(self.names, latent.split(self.action_sizes, dim=-1))))

    def _sum_by_head(self, values):
        return torch.stack([head.sum(-1) for head in values.split(self.action_sizes, dim=-1)], dim=-1)

    @torch.no_grad()
    def act(self, flat_observations, deterministic=True):
        if self.env.debug:
            return self.env.debug_actions(), {}
        latent = (self.network.means(flat_observations) if deterministic
                  else self.network.distribution(flat_observations).sample())
        return self._physical_actions(latent), {}

    @torch.no_grad()
    def _collect(self, on_step):
        env = self.env.core
        obs = env.get_observations()
        shape = (self.rollout_steps, env.num_envs)
        observations = obs.new_empty((*shape, env.num_observations))
        actions = obs.new_empty((*shape, sum(self.action_sizes)))
        values = obs.new_empty((*shape, len(self.names)))
        log_probs, rewards = torch.empty_like(values), torch.empty_like(values)
        terminal_values = torch.zeros_like(values)
        done = torch.empty(shape, dtype=torch.bool, device=self.device)
        terminated, truncated = torch.empty_like(done), torch.empty_like(done)
        for t in range(self.rollout_steps):
            observations[t].copy_(obs)
            if self.env.debug:
                physical = self.env.debug_actions()
            else:
                distribution = self.network.distribution(obs)
                latent = distribution.sample()
                actions[t].copy_(latent)
                log_probs[t].copy_(self._sum_by_head(distribution.log_prob(latent)))
                values[t].copy_(self.network.critic(obs))
                physical = self._physical_actions(latent)
            obs, step_rewards = env.step(physical)
            rewards[t].copy_(torch.stack([step_rewards[name] for name in self.names], dim=-1))
            info = env.last_step_info
            done[t].copy_(info["done"])
            terminated[t].copy_(info["terminated"])
            truncated[t].copy_(info["truncated"])
            if not self.env.debug and info["terminal_observation"] is not None:
                ids = info["truncated"].nonzero().flatten()
                terminal_values[t, ids] = self.network.critic(info["terminal_observation"][ids])
            if on_step is not None:
                on_step()
        self.timesteps += self.rollout_steps
        self.env_steps += self.rollout_steps * env.num_envs
        if self.env.debug:
            return rewards, None

        next_values = torch.cat((values[1:], self.network.critic(obs)[None]))
        next_values = torch.where(truncated[..., None], terminal_values, next_values)
        advantages, returns = compute_gae(rewards, values, next_values, done[..., None], terminated[..., None],
                                          self.settings["discount_factor"], self.settings["gae_lambda"])
        flat_advantages = advantages.flatten(0, 1)
        std, mean = torch.std_mean(flat_advantages, dim=0, correction=0)
        flat_advantages = (flat_advantages - mean) / (std + 1e-8)
        return rewards, (observations.flatten(0, 1), actions.flatten(0, 1), log_probs.flatten(0, 1),
                         flat_advantages, returns.flatten(0, 1))

    def train_iteration(self, *, on_step=None, diagnostics=None):
        if not self.training_available:
            raise RuntimeError("Shared PPO was constructed for inference")
        rewards, batch = self._collect(on_step)
        metrics = {name: {"reward_mean": value} for name, value in zip(self.names, rewards.mean((0, 1)).tolist())}
        if batch is not None:
            cfg = self.settings
            observations, actions, log_probs, advantages, returns = batch
            totals = rewards.new_zeros((3, len(self.names)))
            batch_size = len(observations) // cfg["mini_batches"]
            for _ in range(cfg["learning_epochs"]):
                for ids in torch.randperm(len(observations), device=self.device).split(batch_size):
                    log_prob, entropy, value = self.train_network(observations[ids], actions[ids])
                    ratio = (self._sum_by_head(log_prob) - log_probs[ids]).exp()
                    clipped = ratio.clamp(1 - cfg["ratio_clip"], 1 + cfg["ratio_clip"])
                    advantage = advantages[ids]
                    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean(0)
                    value_loss = (value - returns[ids]).square().mean(0)
                    entropy = self._sum_by_head(entropy).mean(0)
                    loss = (policy_loss + cfg["value_loss_scale"] * value_loss
                            - cfg["entropy_loss_scale"] * entropy).mean()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), cfg["grad_norm_clip"])
                    self.optimizer.step()
                    totals.add_(torch.stack((policy_loss, value_loss, entropy)).detach())
            self.updates += 1
            losses = (totals / (cfg["mini_batches"] * cfg["learning_epochs"])).T.tolist()
            for name, (actor, critic, entropy) in zip(self.names, losses):
                metrics[name].update(policy_loss=actor, value_loss=critic)
                if diagnostics is not None:
                    diagnostics[f"policies/{name}/learning_rate"] = cfg["learning_rate"]
                    diagnostics[f"policies/{name}/entropy_loss"] = -cfg["entropy_loss_scale"] * entropy
        if not all(isfinite(value) for values in metrics.values() for value in values.values()):
            raise RuntimeError("Nonfinite shared PPO training metrics")
        return metrics

    def save(self, path, *, distributed_rng_states=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        metadata = {
            "kind": CHECKPOINT_KIND, "schema": 1, "policy_config": self.config, "signature": self.signature,
            "task_name": self.env.core.scenario.task_name,
            "rollout_steps": self.rollout_steps, "updates": self.updates, "env_steps": self.env_steps,
            "timesteps": self.timesteps, "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "distributed_rng_states": distributed_rng_states or [],
        }
        torch.save({"_genes_gs": metadata, "network": self.network.state_dict(),
                    "optimizer": self.optimizer.state_dict() if self.training_available else None}, temporary)
        temporary.replace(path)

    def load(self, path, *, training=False, restore_rng=True):
        payload = _checkpoint(path)
        metadata = payload["_genes_gs"]
        if (metadata.get("task_name", "chairman") != self.env.core.scenario.task_name
                or metadata["policy_config"] != self.config or metadata["signature"] != self.signature):
            raise ValueError("Shared checkpoint task, configuration, observations or action bounds do not match")
        if training and (not self.training_available or metadata["rollout_steps"] != self.rollout_steps
                         or payload["optimizer"] is None):
            raise ValueError("Resume requires an optimizer and the saved rollout_steps")
        self.network.load_state_dict(payload["network"])
        self.env_steps, self.timesteps, self.updates = (
            metadata["env_steps"], metadata["timesteps"], metadata["updates"])
        if training:
            self.optimizer.load_state_dict(payload["optimizer"])
        if training and restore_rng:
            torch.set_rng_state(metadata["torch_rng_state"])
            if self.device.type == "cuda" and metadata["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(metadata["cuda_rng_state"], self.device)
