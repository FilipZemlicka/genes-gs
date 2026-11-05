"""Dataset Aggregation with a PPO teacher and a state or visual student."""
from pathlib import Path
import json
import torch
from torch import nn
from policy.ppo.ppo import load_teacher, mlp, observation_signature


class Student(nn.Module):
    def __init__(self, obs_dim, actions, cfg):
        super().__init__()
        self.image_shape = None
        if cfg["rendering"]["enabled"]:
            self.image_shape = (cfg["rendering"]["height"], cfg["rendering"]["width"], 3)
            self.encoder = nn.Sequential(nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ELU(),
                                         nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                                         nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
            obs_dim = 32*4*4
        self.actor = mlp(obs_dim, cfg["policy"]["hidden_dims"], actions)

    def forward(self, obs):
        if self.image_shape:
            obs = self.encoder(obs.reshape(-1, *self.image_shape).permute(0, 3, 1, 2))
        return self.actor(obs).tanh()


class DAgger:
    def __init__(self, env, cfg, output):
        self.env, self.cfg, self.output = env, cfg, Path(output)
        self.p, self.d = cfg["policy"], cfg["policy"]["dagger"]
        self.student = Student(env.student_observations().shape[-1], env.num_actions, cfg).to(env.device)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=self.p["learning_rate"])
        self.iteration, self.size, self.pointer = 0, 0, 0
        self.buffer = self.labels = None
        self.visual = cfg["rendering"]["enabled"]

    def _append(self, obs, labels):
        cap = self.d["buffer_capacity"]
        incoming = obs.detach().cpu()
        if self.visual:
            incoming = (incoming.clamp(0, 1)*255).round().byte()
        labels = labels.detach().cpu()
        if self.buffer is None:
            self.buffer = torch.empty(cap, obs.shape[-1], dtype=incoming.dtype, device="cpu")
            self.labels = torch.empty(cap, labels.shape[-1], device="cpu")
        if len(incoming) >= cap:
            self.buffer.copy_(incoming[-cap:])
            self.labels.copy_(labels[-cap:])
            self.pointer, self.size = 0, cap
        else:
            ids = (torch.arange(len(incoming), device="cpu")+self.pointer) % cap
            self.buffer[ids], self.labels[ids] = incoming, labels
            self.pointer = (self.pointer+len(incoming)) % cap
            self.size = min(cap, self.size+len(incoming))

    def save(self):
        path = self.output / f"checkpoint_{self.iteration:06d}.pt"
        torch.save({"kind": "dagger", "iteration": self.iteration, "model": self.student.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "config": self.cfg,
                    "signature": observation_signature(self.cfg),
                    "curriculum": self.env.curriculum.state_dict() if self.env.curriculum else None,
                    "buffer": None if self.buffer is None else self.buffer[:self.size].clone(),
                    "labels": None if self.labels is None else self.labels[:self.size].clone()}, path)
        return path

    def load(self, path, training=False):
        state = torch.load(path, map_location=self.env.device, weights_only=False)
        if state["kind"] != "dagger" or state["signature"] != observation_signature(self.cfg):
            raise ValueError("DAgger checkpoint does not match this task")
        previous = state["config"]
        if previous["rendering"]["enabled"] != self.visual or (self.visual and (previous["rendering"]["width"], previous["rendering"]["height"]) != (self.cfg["rendering"]["width"], self.cfg["rendering"]["height"])) or previous["env"]["observations"]["student"] != self.cfg["env"]["observations"]["student"]:
            raise ValueError("Student observation layout differs from the checkpoint")
        self.student.load_state_dict(state["model"])
        self.iteration = state["iteration"]
        if training:
            self.optimizer.load_state_dict(state["optimizer"])
            if state.get("buffer") is not None:
                obs = state["buffer"].float()
                self._append(obs/255 if self.visual else obs, state["labels"])
            if self.env.curriculum is not None and state.get("curriculum") is not None:
                self.env.curriculum.load_state_dict(state["curriculum"])
                self.env.reset()

    def train(self):
        if not self.d["teacher_checkpoint"]:
            raise ValueError("DAgger requires policy.dagger.teacher_checkpoint=<PPO checkpoint>")
        teacher, _ = load_teacher(self.d["teacher_checkpoint"], self.env)
        for _ in range(self.p["iterations"]):
            beta = self.d["beta"] * self.d["beta_decay"]**self.iteration
            with torch.no_grad():
                for _ in range(self.p["rollout_steps"]):
                    teacher_action = teacher.act(self.env.get_observations()["policy"], True)[0]
                    student_obs = self.env.student_observations()
                    self._append(student_obs, teacher_action)
                    use_teacher = torch.rand(self.env.num_envs, 1, device=self.env.device) < beta
                    action = torch.where(use_teacher, teacher_action, self.student(student_obs))
                    self.env.step(action)
            losses = []
            for _ in range(self.p["epochs"]):
                for ids in torch.randperm(self.size, device="cpu").split(self.p["minibatch_size"]):
                    obs = self.buffer[ids].to(self.env.device).float()
                    if self.visual:
                        obs = obs/255
                    target = self.labels[ids].to(self.env.device)
                    loss = (self.student(obs)-target).square().mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.p["max_grad_norm"])
                    self.optimizer.step()
                    losses.append(float(loss.detach()))
            self.iteration += 1
            metrics = {"iteration": self.iteration, "imitation_loss": sum(losses)/len(losses), "samples": self.size, "beta": beta}
            with (self.output/"metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics)+"\n")
            print(json.dumps(metrics), flush=True)
            if self.iteration % self.p["save_interval"] == 0:
                self.save()
        return self.save()

    @torch.no_grad()
    def action(self):
        return self.student(self.env.student_observations())

