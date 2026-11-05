"""Six independent PPO actors/critics sharing a vector environment's transitions."""
from copy import deepcopy
import importlib
from math import isfinite, log
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal

from data.robot.g1.spec import G1_JOINT_NAMES, UPPER_JOINT_NAMES, LEG_JOINT_NAMES
from policy.ppo.ppo import compute_gae
from utils.config import ROOT
from utils.rewards import RewardManager


ACTION_GROUPS = {
    "right_arm": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("right_") and "hand_" not in n),
    "right_fingers": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("right_hand_")),
    "left_arm": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("left_") and "hand_" not in n),
    "left_fingers": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("left_hand_")),
    "waist": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("waist_")),
    "walking": ("vx", "vy", "yaw_rate"),
}
DEFAULTS = dict(actor_hidden_dims=[256, 128], critic_hidden_dims=[256, 128],
                activation="elu", learning_rate=3e-4, initial_std=.5,
                gamma=.99, gae_lambda=.95, clip_ratio=.2, value_coef=.5,
                entropy_coef=.005, max_grad_norm=1., epochs=4, minibatch_size=512)


def load_policy_config(path="chairman/policies/ppo"):
    """Read a standalone policy YAML, independent of the old pipeline configs."""
    import yaml
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / "configs" / path
    if not path.suffix:
        path = path.with_suffix(".yaml")
    with path.open() as handle:
        return yaml.safe_load(handle)


def observation_fields(config):
    """Union needed by ChairmanEnv; each policy then selects its own components."""
    fields = []
    for supplied in config["policies"].values():
        cfg = {**config.get("defaults", {}), **supplied}
        for key in ("observations", "critic_observations"):
            for item in cfg.get(key, []):
                field = item if isinstance(item, str) else item["field"]
                if field not in fields:
                    fields.append(field)
    return tuple(fields)


def network(inputs, hidden, outputs, activation):
    activations = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}
    if activation not in activations:
        raise ValueError(f"Unknown activation {activation!r}")
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), activations[activation]()))
        inputs = width
    final = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(final.weight, gain=.01 if outputs > 1 else 1.)
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


class PartPolicy(nn.Module):
    def __init__(self, actor_obs_dim, critic_obs_dim, low, high, cfg):
        super().__init__()
        self.actor = network(actor_obs_dim, cfg["actor_hidden_dims"], len(low), cfg["activation"])
        self.critic = network(critic_obs_dim, cfg["critic_hidden_dims"], 1, cfg["activation"])
        self.log_std = nn.Parameter(torch.full((len(low),), log(cfg["initial_std"]), device=low.device))
        self.register_buffer("center", (high+low)/2)
        self.register_buffer("scale", (high-low)/2)

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-5, 2).exp())

    def log_prob(self, dist, raw):
        correction = 2*(log(2)-raw-nn.functional.softplus(-2*raw))
        return (dist.log_prob(raw)-correction-self.scale.log()).sum(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class MultiPPO(nn.Module):
    """Independent PPO: six losses/critics, never a joint summed policy ratio.

    Observation dimensions come from env.observation_slices. Actions are absolute
    joint angles and walking velocities, affine-scaled to the environment bounds.
    """
    def __init__(self, env, config):
        super().__init__()
        if config.get("name") != "multi_ppo" or set(config.get("policies", {})) != set(ACTION_GROUPS):
            raise ValueError("multi_ppo requires exactly the six named action groups")
        self.config = deepcopy(config)
        self.device = torch.device(env.device)
        self.num_actions = env.num_actions
        self.obs_dim = env.num_observations
        self.models = nn.ModuleDict()
        self.optimizers, self.settings = {}, {}
        self.actor_indices, self.critic_indices, self.action_indices = {}, {}, {}
        self.updates = 0
        self.env_steps = 0
        owned = []
        for name, names in ACTION_GROUPS.items():
            supplied = config["policies"][name]
            cfg = {**DEFAULTS, **config.get("defaults", {}), **supplied}
            self._validate(cfg)
            self.settings[name] = cfg
            action_ids = [env.action_names.index(n) for n in names]
            owned.extend(action_ids)
            ids = torch.tensor(action_ids, device=self.device)
            self.action_indices[name] = ids
            self.actor_indices[name] = self._observation_indices(env, name, cfg["observations"])
            self.critic_indices[name] = self._observation_indices(env, name, cfg.get("critic_observations", cfg["observations"]))
            low, high = env.action_space.low[ids], env.action_space.high[ids]
            if not (torch.isfinite(low).all() and torch.isfinite(high).all() and (high > low).all()):
                raise ValueError("Policy actions require finite increasing bounds")
            model = PartPolicy(len(self.actor_indices[name]), len(self.critic_indices[name]), low, high, cfg).to(self.device)
            self.models[name] = model
            self.optimizers[name] = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        if sorted(owned) != list(range(self.num_actions)):
            raise ValueError("Policy groups must own every action exactly once")
        self.signature = {"actions": tuple(env.action_names),
                          "slices": {key: (value.start, value.stop, value.step)
                                     for key, value in env.observation_slices.items()}}
        self.reward_manager = None
        if "reward_terms" in config:
            module = importlib.import_module(f"task.{env.scenario.task_name}.rewards")
            self.reward_manager = RewardManager(config, env.scenario.num_stages, self.device,
                                                task_module=module)
            env.include_contacts = self.reward_manager.requires_contacts
            env.include_reward_joint_targets = self.reward_manager.requires_joint_targets

    @staticmethod
    def _validate(cfg):
        for key in ("actor_hidden_dims", "critic_hidden_dims"):
            if not isinstance(cfg[key], (list, tuple)) or any(type(n) is not int or n < 1 for n in cfg[key]):
                raise ValueError(f"{key} must be a list of positive widths")
        for key in ("epochs", "minibatch_size"):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("learning_rate", "initial_std", "max_grad_norm", "clip_ratio"):
            if not isfinite(cfg[key]) or cfg[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("gamma", "gae_lambda"):
            if not isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
                raise ValueError(f"{key} must lie in [0, 1]")
        for key in ("value_coef", "entropy_coef"):
            if not isfinite(cfg[key]) or cfg[key] < 0:
                raise ValueError(f"{key} must be finite and nonnegative")

    def _observation_indices(self, env, owner, fields):
        if not isinstance(fields, list) or not fields:
            raise ValueError("observations must be a nonempty list")
        result = []
        for item in fields:
            field = item if isinstance(item, str) else item["field"]
            if field not in env.observation_slices:
                raise ValueError(f"{owner}: observation {field!r} is absent from ChairmanEnv.observation_fields")
            span = env.observation_slices[field]
            if isinstance(item, str):
                result.extend(range(span.start, span.stop))
                continue
            group = item.get("group", owner)
            names = LEG_JOINT_NAMES if group == "legs" else ACTION_GROUPS.get(group)
            if names is None:
                raise ValueError(f"Unknown observation joint group {group!r}")
            if field in ("joint_position", "joint_velocity"):
                order = G1_JOINT_NAMES
            elif field == "previous_action":
                order = env.action_names
            else:
                raise ValueError("Group selection supports joint_position, joint_velocity, previous_action")
            if any(n not in order for n in names):
                raise ValueError(f"{group} is not a joint group for {field}")
            result.extend(span.start+order.index(n) for n in names)
        if len(set(result)) != len(result):
            raise ValueError(f"{owner}: duplicate observation components")
        return torch.tensor(result, device=self.device, dtype=torch.long)

    def _check_obs(self, obs):
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim or obs.device != self.device:
            raise ValueError(f"Expected observations [N, {self.obs_dim}] on {self.device}")

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Return (combined [N,34] actions, per-policy rollout data)."""
        self._check_obs(obs)
        actions = torch.empty(len(obs), self.num_actions, device=self.device)
        data = {}
        for name, model in self.models.items():
            actor_obs = obs.index_select(-1, self.actor_indices[name])
            critic_obs = obs.index_select(-1, self.critic_indices[name])
            dist = model.distribution(actor_obs)
            raw = dist.mean if deterministic else dist.sample()
            actions[:, self.action_indices[name]] = model.center+model.scale*raw.tanh()
            data[name] = dict(obs=actor_obs, critic_obs=critic_obs, raw=raw,
                              logp=model.log_prob(dist, raw), value=model.value(critic_obs))
        return actions, data

    @torch.no_grad()
    def values(self, obs):
        self._check_obs(obs)
        return {name: model.value(obs.index_select(-1, self.critic_indices[name]))
                for name, model in self.models.items()}

    @torch.no_grad()
    def collect(self, env, reward_fn=None, rollout_steps=32):
        """Collect on-policy data. reward_fn(env) -> [N] or {policy: [N]}.

        Without a callback, use the task RewardManager configured in YAML.
        Callbacks run after env.step: use last_step_info['reward_state'] for
        completed-step poses, rather than the post-reset env.state.
        """
        if reward_fn is None:
            reward_fn = self.reward_manager
        if reward_fn is None:
            raise ValueError("Provide reward_fn or configure reward_terms and per-policy rewards")
        if type(rollout_steps) is not int or rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")
        batches = {name: [] for name in self.models}
        obs = env.get_observations()
        for _ in range(rollout_steps):
            action, data = self.act(obs)
            obs = env.step(action)
            info = env.last_step_info
            reward = reward_fn(env)
            done = info["done"]
            # Time limits bootstrap; physical failures and final success do not.
            terminated = info.get("terminated", done & ~info["timed_out"])
            terminal = info["terminal_observation"]
            bootstrap_obs = obs if terminal is None else torch.where(done[:, None], terminal, obs)
            next_values = self.values(bootstrap_obs)
            for name in self.models:
                r = reward[name] if isinstance(reward, dict) else reward
                if r.shape != done.shape or r.device != self.device or not torch.isfinite(r).all():
                    raise ValueError("Rewards must be finite [num_envs] tensors on the policy device")
                row = {**data[name], "reward": r, "done": done, "terminated": terminated,
                       "next_value": next_values[name]}
                batches[name].append({key: value.clone() for key, value in row.items()})
        self.env_steps += rollout_steps * env.num_envs
        return {name: {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
                for name, rows in batches.items()}

    def update(self, batches):
        """Optimize each actor/critic using its own GAE and PPO clipping."""
        metrics = {}
        for name, model in self.models.items():
            cfg, batch = self.settings[name], batches[name]
            with torch.no_grad():
                advantage, returns = compute_gae(batch["reward"], batch["value"], batch["next_value"],
                                                batch["done"], batch["terminated"], cfg["gamma"], cfg["gae_lambda"])
                advantage, returns = advantage.flatten(), returns.flatten()
                advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)
            flat = {key: value.detach().flatten(0, 1) for key, value in batch.items()}
            losses = []
            for _ in range(cfg["epochs"]):
                for ids in torch.randperm(len(advantage), device=self.device).split(cfg["minibatch_size"]):
                    dist = model.distribution(flat["obs"][ids])
                    ratio = (model.log_prob(dist, flat["raw"][ids])-flat["logp"][ids]).exp()
                    policy_loss = -torch.minimum(ratio*advantage[ids], ratio.clamp(1-cfg["clip_ratio"], 1+cfg["clip_ratio"])*advantage[ids]).mean()
                    value_loss = (model.value(flat["critic_obs"][ids])-returns[ids]).square().mean()
                    loss = policy_loss+cfg["value_coef"]*value_loss-cfg["entropy_coef"]*dist.entropy().sum(-1).mean()
                    self.optimizers[name].zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                    self.optimizers[name].step()
                    losses.append(float(loss.detach()))
            metrics[name] = {"loss": sum(losses)/len(losses), "reward_mean": float(batch["reward"].mean())}
        self.updates += 1
        return metrics

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(kind="multi_ppo", config=self.config, signature=self.signature,
                        model=self.state_dict(), updates=self.updates, env_steps=self.env_steps,
                        optimizers={name: opt.state_dict() for name, opt in self.optimizers.items()}), path)

    def load(self, path, *, training=True):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["kind"] != "multi_ppo" or state["config"] != self.config or state["signature"] != self.signature:
            raise ValueError("Checkpoint policy config/observation/action layout does not match")
        self.load_state_dict(state["model"])
        self.updates = state["updates"]
        self.env_steps = state.get("env_steps", 0)
        if training:
            for name, opt in self.optimizers.items():
                opt.load_state_dict(state["optimizers"][name])
        self.train(training)
