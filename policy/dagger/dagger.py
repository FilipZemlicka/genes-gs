"""Recurrent DAgger for the six Chairman IPPO teachers."""
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from configs.g1 import G1_JOINT_NAMES
from policy.layout import ACTION_GROUPS
from utils.augmentation import GaussianNoise, nonnegative, rgb_brightness_noise
from utils.config import ROOT
from utils.training_console import DAggerConsole
from utils.walk import WalkingController
from .legacy import DAgger, Student  # entry points for the earlier PPO pipeline
from .replay import SequenceReplay
from .student_net import EMBEDDING_SIZE


class StudentController:
    """Online RGB, sensor and per-environment recurrent state."""

    def __init__(self, env, net, encoder, renderer, settings, *, capture_rgb=False, augmentation=None):
        self.env, self.net, self.encoder, self.renderer = env, net, encoder, renderer
        if capture_rgb and env.num_envs != 1:
            raise ValueError("Student FPV recording requires one environment")
        self.capture_rgb = capture_rgb
        self.models = net.heads
        self.settings = settings
        self.interval = settings["camera_interval_steps"]
        self.image_batch = settings["gs"]["batch_size"]
        joints = env.state.robot.joints.names
        self.joint_ids = torch.tensor([joints.index(name) for name in G1_JOINT_NAMES], device=env.device)
        self.imu = env.state.robot.links.names.index(settings["imu_link"])
        world_gravity = torch.tensor(env.scenario.gravity, dtype=torch.float32, device=env.device)
        self.gravity = nn.functional.normalize(world_gravity, dim=0)
        augmentation = {} if augmentation is None else augmentation
        joint_count = len(G1_JOINT_NAMES)
        self.proprio_noise = GaussianNoise({
            "joint_position": slice(0, joint_count),
            "joint_velocity": slice(joint_count, 2 * joint_count),
            "imu_gyro": slice(2 * joint_count, 2 * joint_count + 3),
            "projected_gravity": slice(2 * joint_count + 3, 2 * joint_count + 6),
        }, world_gravity, augmentation.get("observations"))
        self.rgb_brightness_std = nonnegative(augmentation.get("rgb_brightness_std", 0),
                                             "augmentation.rgb_brightness_std")
        self.indices = {name: torch.tensor([env.action_names.index(action) for action in names], device=env.device)
                        for name, names in ACTION_GROUPS.items()}
        self.action_order = torch.cat(list(self.indices.values())).argsort()
        self.center = (env.action_space.high + env.action_space.low) / 2
        self.scale = (env.action_space.high - env.action_space.low) / 2
        self.signature = {"actions": tuple(env.action_names), "joint_order": G1_JOINT_NAMES,
                          "imu_link": settings["imu_link"], "control_dt": env.control_dt,
                          "low": env.action_space.low.tolist(), "high": env.action_space.high.tolist()}
        self.embedding = torch.empty(env.num_envs, EMBEDDING_SIZE, dtype=torch.float16, device=env.device)
        self.hidden = torch.zeros(env.num_envs, net.hidden_size, device=env.device)
        self.clear_memory()

    def clear_memory(self):
        self.generation = torch.full((self.env.num_envs,), -1, dtype=torch.long, device=self.env.device)
        self.hidden.zero_()
        self.tick = 0
        self.last_rgb = None

    def _proprio(self):
        robot = self.env.state.robot
        pose = robot.links.quaternion[:, self.imu]
        gyro = WalkingController.rotate_world_to_body(pose, robot.links.angular_velocity[:, self.imu])
        # Robot-frame direction of gravity from the IMU orientation estimate.
        gravity = WalkingController.rotate_world_to_body(pose, self.gravity.expand_as(gyro))
        proprio = torch.cat((robot.joints.position.index_select(1, self.joint_ids),
                             robot.joints.velocity.index_select(1, self.joint_ids), gyro, gravity), dim=-1)
        return self.proprio_noise(proprio)

    def _refresh_images(self, resets):
        if self.tick % self.interval == 0:
            worlds = range(self.env.num_envs)
        else:
            worlds = resets.nonzero().flatten()
        for start in range(0, len(worlds), self.image_batch):
            end = min(start + self.image_batch, len(worlds))
            selection = slice(start, end) if isinstance(worlds, range) else worlds[start:end]
            rgb = rgb_brightness_noise(self.renderer.render(self.env.state, selection), self.rgb_brightness_std)
            self.embedding[selection] = self.encoder(rgb).to(self.embedding.dtype)
            if self.capture_rgb:
                self.last_rgb = rgb[0]

    @torch.no_grad()
    def observe(self):
        generation = self.env.reset_generation
        reset = generation.ne(self.generation)
        self._refresh_images(reset)
        self.generation.copy_(generation)
        self.tick += 1
        proprio = self._proprio()
        previous = self.hidden.masked_fill(reset[:, None], 0)
        features = self.net.recurrent_inputs(self.embedding, proprio)
        self.hidden = self.net.gru(features, previous)
        heads = self.net.actions(self.hidden)
        normalized = torch.cat(list(heads.values()), dim=-1).index_select(1, self.action_order)
        return self.center + self.scale * normalized, {
            "embedding": self.embedding, "proprio": proprio, "hidden": previous, "reset": reset,
        }

    def act(self, _observations, deterministic=True):
        actions, _ = self.observe()
        return actions, {"student_rgb": self.last_rgb} if self.capture_rgb else {}

    def target(self, physical_actions):
        return ((physical_actions - self.center) / self.scale).clamp(-1, 1)


def apply_head_gradients(net, losses, max_norm):
    """Update each head from its MSE and average unit-norm shared gradients."""
    shared = (*net.gru.parameters(), *net.shared.parameters())
    accum = [torch.zeros_like(parameter) for parameter in shared]
    for index, (name, loss) in enumerate(losses.items()):
        head = tuple(net.heads[name].parameters())
        grads = torch.autograd.grad(loss, shared + head, retain_graph=index + 1 < len(losses))
        shared_grads = grads[:len(shared)]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(grad) for grad in shared_grads]))
        weight = (norm.clamp_min(1e-8) * len(losses)).reciprocal()
        for total, grad in zip(accum, shared_grads):
            total.add_(grad * weight)
        for parameter, grad in zip(head, grads[len(shared):]):
            parameter.grad = grad
    for parameter, grad in zip(shared, accum):
        parameter.grad = grad
    nn.utils.clip_grad_norm_(net.parameters(), max_norm)


class ChairmanDAgger:
    def __init__(self, controller, teacher, cfg, output, teacher_policy_config):
        self.controller, self.teacher = controller, teacher
        self.env, self.net = controller.env, controller.net
        self.cfg, self.output = cfg, output
        self.teacher_policy_config = teacher_policy_config
        self.settings = cfg["training"]
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.settings["learning_rate"])
        self.replay = SequenceReplay(self.settings["replay_steps"], self.env.num_envs, self.env.num_actions,
                                     self.net.hidden_size, self.env.device)
        self.iteration = self.env_steps = 0

    @torch.no_grad()
    def collect(self, beta):
        steps = self.settings["rollout_steps"]
        teacher_steps = torch.zeros((), dtype=torch.long, device=self.env.device)
        flat = self.env.get_observations()
        for _ in range(steps):
            student_action, observation = self.controller.observe()
            teacher_action, _ = self.teacher.act(flat, deterministic=True)
            self.replay.append({**observation, "target": self.controller.target(teacher_action)})
            use_teacher = torch.rand(self.env.num_envs, 1, device=self.env.device) < beta
            teacher_steps.add_(use_teacher.sum())
            flat, _ = self.env.step(torch.where(use_teacher, teacher_action, student_action))
        samples = steps * self.env.num_envs
        self.env_steps += samples
        return float(teacher_steps) / samples

    def learn(self):
        burn = self.settings["burn_in"]
        length = burn + self.settings["sequence_length"]
        count = self.settings["updates_per_iteration"]
        if self.replay.size < length:
            return {}
        sums = torch.zeros(len(ACTION_GROUPS), device=self.env.device)
        for _ in range(count):
            batch, hidden = self.replay.sample(length, self.settings["minibatch_sequences"])
            if burn:
                with torch.no_grad():
                    hidden = self.net.unroll(batch["embedding"][:burn], batch["proprio"][:burn],
                                             batch["reset"][:burn], hidden)[-1]
            sequence = self.net.unroll(batch["embedding"][burn:], batch["proprio"][burn:],
                                       batch["reset"][burn:], hidden)
            actions = self.net.actions(sequence)
            target = batch["target"][burn:]
            losses = {name: nn.functional.mse_loss(action, target.index_select(-1, self.controller.indices[name]))
                      for name, action in actions.items()}
            self.optimizer.zero_grad(set_to_none=True)
            apply_head_gradients(self.net, losses, self.settings["max_grad_norm"])
            self.optimizer.step()
            sums.add_(torch.stack([loss.detach() for loss in losses.values()]))
        return dict(zip(ACTION_GROUPS, (sums / count).tolist()))

    @torch.no_grad()
    def refresh_hidden(self):
        # Refresh the live memory with current weights/normalization after learning.
        burn = min(self.settings["burn_in"], self.replay.size)
        if burn:
            history = self.replay.tail(burn, ("embedding", "proprio", "reset", "hidden"))
            self.controller.hidden = self.net.unroll(history["embedding"], history["proprio"], history["reset"],
                                                     history["hidden"][0].float())[-1]

    def save(self):
        path = self.output / f"checkpoint_{self.env_steps:012d}.pt"
        temporary = path.with_suffix(".pt.tmp")
        payload = {
            "kind": "chairman_dagger", "schema": 1,
            "task_name": self.cfg.get("task", "chairman"),
            "student": self.net.state_dict(), "encoder": self.controller.encoder.state_dict(),
            "student_config": self.cfg["student"], "teacher_policy_config": self.teacher_policy_config,
            "teacher_checkpoint": self.cfg["teacher"]["checkpoint"], "signature": self.controller.signature,
            "optimizer": self.optimizer.state_dict(), "iteration": self.iteration, "env_steps": self.env_steps,
            "replay": self.replay.state_dict() if self.settings["save_replay"] else None,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.env.device) if self.env.device.type == "cuda" else None,
        }
        torch.save(payload, temporary)
        temporary.replace(path)
        return path

    def resume(self, payload):
        # Compare resource paths so either relative or absolute CLI overrides can resume a run.
        old_teacher = (ROOT / Path(payload["teacher_checkpoint"]).expanduser()).resolve()
        new_teacher = (ROOT / Path(self.cfg["teacher"]["checkpoint"]).expanduser()).resolve()
        if old_teacher != new_teacher:
            raise ValueError("DAgger resume requires the teacher checkpoint used by the saved run")
        self.optimizer.load_state_dict(payload["optimizer"])
        self.iteration, self.env_steps = payload["iteration"], payload["env_steps"]
        if payload["replay"] is not None:
            self.replay.load_state_dict(payload["replay"])
        torch.set_rng_state(payload["cpu_rng"])
        if self.env.device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], self.env.device)

    def train(self, writer=None):
        self.env.reset(stage0_only=not self.env.scenario.reset_curriculum_enabled)
        self.controller.clear_memory()
        iterations = self.settings["iterations"]
        console = DAggerConsole(iterations, self.env_steps, ACTION_GROUPS)
        last = None
        for iteration in range(1, iterations + 1):
            start = perf_counter()
            beta = max(self.settings["beta_min"], self.settings["beta"] * self.settings["beta_decay"]**self.iteration)
            actual = self.collect(beta)
            collection_seconds = perf_counter() - start
            latest = self.replay.tail(self.settings["rollout_steps"], ("proprio",))
            self.net.normalizer.observe(latest["proprio"])
            losses = self.learn()
            self.refresh_hidden()
            self.iteration += 1
            metrics = {"iteration": self.iteration, "env_steps": self.env_steps,
                       "beta": beta, "teacher_fraction": actual, "samples": self.replay.size * self.env.num_envs,
                       "collection_seconds": collection_seconds, "seconds": perf_counter() - start,
                       "head_mse": losses}
            if losses:
                metrics["imitation_loss"] = sum(losses.values()) / len(losses)
            with (self.output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
            if writer is not None:
                for name, loss in losses.items():
                    writer.add_scalar(f"loss/{name}", loss, self.env_steps)
                writer.add_scalar("dagger/beta", beta, self.env_steps)
                writer.add_scalar("dagger/teacher_fraction", actual, self.env_steps)
                if losses:
                    writer.add_scalar("loss/mean", metrics["imitation_loss"], self.env_steps)
            if self.iteration % self.settings["save_interval"] == 0 or iteration == iterations:
                last = self.save()
            console.update(iteration, metrics, collection_seconds=collection_seconds, checkpoint=last)
        return last
