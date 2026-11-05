"""Clipped PPO with vector rollouts, GAE and timeout bootstrapping."""
from pathlib import Path
import json
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim, hidden, output_dim):
    layers = []
    for width in hidden:
        layers += [nn.Linear(input_dim, width), nn.ELU()]
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg):
        super().__init__()
        self.actor = mlp(obs_dim, cfg["hidden_dims"], action_dim)
        self.critic = mlp(obs_dim, cfg["hidden_dims"], 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(torch.log(torch.tensor(cfg["initial_std"])))))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-5, 2).exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @staticmethod
    def log_prob(dist, raw):
        # Stable change-of-variables correction for tanh-squashed actions.
        correction = 2 * (torch.log(torch.tensor(2.0, device=raw.device)) - raw - nn.functional.softplus(-2*raw))
        return (dist.log_prob(raw) - correction).sum(-1)

    def act(self, obs, deterministic=False):
        dist = self.distribution(obs)
        raw = dist.mean if deterministic else dist.sample()
        return raw.tanh(), self.log_prob(dist, raw), self.value(obs), raw


def observation_signature(cfg):
    return {"task": cfg["task"]["name"], "stages": cfg["task"]["stages"],
            "robot": cfg["robot"]["name"], "action_mode": cfg["env"]["action_mode"],
            "fields": cfg["env"]["observations"]["policy"]}


def load_teacher(path, env):
    from utils.config import ROOT
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    state = torch.load(path, map_location=env.device, weights_only=False)
    if state["kind"] != "ppo" or state["signature"] != observation_signature(env.cfg):
        raise ValueError("Teacher checkpoint does not match task/observations")
    obs_dim = env.get_observations()["policy"].shape[-1]
    model = ActorCritic(obs_dim, env.num_actions, state["config"]["policy"]).to(env.device)
    model.load_state_dict(state["model"])
    return model.eval(), state


class PPO:
    def __init__(self, env, cfg, output):
        self.env, self.cfg, self.output = env, cfg, Path(output)
        self.p = cfg["policy"]
        self.model = ActorCritic(env.get_observations()["policy"].shape[-1], env.num_actions, self.p).to(env.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.p["learning_rate"])
        self.iteration = 0

    def load(self, path, training=False):
        model, state = load_teacher(path, self.env)
        if training and state["config"]["policy"]["hidden_dims"] != self.p["hidden_dims"]:
            raise ValueError("Resume requires policy.hidden_dims matching the checkpoint")
        self.model = model
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.p["learning_rate"])
        self.iteration = state["iteration"]
        if training:
            self.optimizer.load_state_dict(state["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = self.p["learning_rate"]
            if self.env.curriculum is not None and state.get("curriculum") is not None:
                self.env.curriculum.load_state_dict(state["curriculum"])
                self.env.reset()

    def save(self):
        path = self.output / f"checkpoint_{self.iteration:06d}.pt"
        torch.save({"kind": "ppo", "iteration": self.iteration, "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "config": self.cfg,
                    "signature": observation_signature(self.cfg),
                    "curriculum": self.env.curriculum.state_dict() if self.env.curriculum else None}, path)
        return path

    def train(self):
        p, env = self.p, self.env
        self.model.train()
        obs = env.get_observations()["policy"]
        for _ in range(p["iterations"]):
            batch = {key: [] for key in ("obs", "raw", "logp", "value", "reward", "done", "terminated", "next_value")}
            successes, episodes = 0, 0
            with torch.no_grad():
                for _ in range(p["rollout_steps"]):
                    action, logp, value, raw = self.model.act(obs)
                    next_obs, reward, done, info = env.step(action)
                    if not torch.isfinite(reward).all():
                        raise RuntimeError("Non-finite reward")
                    for key, tensor in {"obs": obs, "raw": raw, "logp": logp, "value": value,
                                        "reward": reward, "done": done, "terminated": info["terminated"],
                                        "next_value": self.model.value(info["terminal_observation"]["policy"])}.items():
                        batch[key].append(tensor.clone())
                    obs = next_obs["policy"]
                    successes += int(info["task_success"].sum())
                    episodes += int(done.sum())
            b = {key: torch.stack(value) for key, value in batch.items()}
            advantage, returns = compute_gae(b["reward"], b["value"], b["next_value"], b["done"], b["terminated"], p["gamma"], p["gae_lambda"])
            b = {key: value.flatten(0, 1) for key, value in b.items()}
            returns = returns.flatten()
            advantage = advantage.flatten()
            advantage = (advantage-advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
            count = len(advantage)
            losses = []
            for _ in range(p["epochs"]):
                indices = torch.randperm(count, device=env.device)
                for ids in indices.split(p["minibatch_size"]):
                    dist = self.model.distribution(b["obs"][ids])
                    logp = self.model.log_prob(dist, b["raw"][ids])
                    ratio = (logp-b["logp"][ids]).exp()
                    actor_loss = -torch.minimum(ratio*advantage[ids], ratio.clamp(1-p["clip_ratio"], 1+p["clip_ratio"])*advantage[ids]).mean()
                    value_loss = (self.model.value(b["obs"][ids])-returns[ids]).square().mean()
                    loss = actor_loss + p["value_coef"]*value_loss - p["entropy_coef"]*dist.entropy().sum(-1).mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), p["max_grad_norm"])
                    self.optimizer.step()
                    losses.append(float(loss.detach()))
            self.iteration += 1
            metrics = {"iteration": self.iteration, "reward_mean": float(b["reward"].mean()),
                       "loss": sum(losses)/len(losses), "episodes": episodes, "successes": successes,
                       "unlocked_stage": env.curriculum.max_unlocked_stage if env.curriculum else 0}
            with (self.output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics)+"\n")
            print(json.dumps(metrics), flush=True)
            if self.iteration % p["save_interval"] == 0:
                self.save()
        return self.save()

    @torch.no_grad()
    def action(self):
        return self.model.act(self.env.get_observations()["policy"], deterministic=True)[0]


def compute_gae(reward, value, next_value, done, terminated, gamma, lam):
    advantage = torch.zeros_like(reward)
    running = torch.zeros_like(reward[0])
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value[t] * (~terminated[t]) - value[t]
        running = delta + gamma * lam * (~done[t]) * running
        advantage[t] = running
    return advantage, advantage+value

