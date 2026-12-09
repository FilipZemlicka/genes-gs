"""TensorBoard telemetry for the two Chairman training runners."""

from time import perf_counter

import numpy as np
import torch


STAGE_METRICS = ("samples", "successes", "failures", "timeouts", "truncations",
                 "terminal_failures", "completed_seconds", "successful_seconds", "resets_into_stage")


class TrainingTensorBoard:
    """Reduce completed steps on the simulation device and log once per rollout."""

    def __init__(self, directory, env, *, distributed=None):
        self.env = env
        self.distributed = distributed
        self.stage_ids = torch.arange(env.scenario.num_stages, device=env.device)
        manager = env.reward_manager
        self.term_stages = {
            name: tuple(range(env.scenario.num_stages)) if term.stages is None else term.stages
            for name, term in manager.terms.items()
        }
        self.weights = manager.weights
        self.policy_names = tuple(self.weights)
        self.episode_metrics = ("completed", "successes", "length_steps",
                                *(f"return/{name}" for name in self.policy_names))
        self.stage_shape = (env.scenario.num_stages, len(STAGE_METRICS))
        self.episode_shape = (env.scenario.num_stages, len(self.episode_metrics))
        self.episode_start = env.state.stage.clone()
        self.episode_steps = torch.zeros_like(self.episode_start)
        self.episode_returns = env.state.robot.position.new_zeros((env.num_envs, len(self.policy_names)))
        self.stage_totals = [[0, 0] for _ in range(env.scenario.num_stages)]
        self.episode_totals = [[0, 0] for _ in range(env.scenario.num_stages + 1)]
        self.started_at = perf_counter()
        self.writer = None
        if distributed is None or distributed.is_primary:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(directory))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.writer is not None:
            self.writer.close()

    def begin_iteration(self):
        self.iteration_start = perf_counter()
        self.control_steps = 0
        self.stage_sums = torch.zeros(self.stage_shape, device=self.env.device)
        self.episode_sums = torch.zeros(self.episode_shape, device=self.env.device)
        self.failure_sums = {}
        self.term_sums = None
        self.action_sums = None

    @torch.no_grad()
    def observe_step(self):
        env = self.env
        info = env.last_step_info
        stage_mask = (self.stage_ids[:, None] == info["stage_before"]).float()
        finished = info["success"] | info["term"]
        elapsed = info["reward_state"].stage_elapsed.float()
        stage_values = torch.stack((
            torch.ones_like(finished), info["success"], info["term"], info["timed_out"],
            info["truncated"], info["terminated"] & ~info["task_success"],
            elapsed * finished, elapsed * info["success"],
        ), dim=1)
        self.stage_sums[:, :-1].add_(stage_mask @ stage_values)
        self.stage_sums[:, -1].add_((self.stage_ids[:, None] == info["reset_stage"]).sum(dim=1))
        failures = info["failure_masks"]
        if failures:
            masks = torch.stack(tuple(failures.values()), dim=1) & info["term"][:, None]
            counts = stage_mask @ masks.float()
            for name, count in zip(failures, counts.unbind(1)):
                self.failure_sums[name] = self.failure_sums.get(name, 0) + count

        components = env.reward_manager.last_components
        if components:
            totals = stage_mask @ torch.stack(tuple(components.values()), dim=1).float()
            self.term_sums = totals if self.term_sums is None else self.term_sums + totals

        done = info["done"]
        self.episode_steps.add_(1)
        self.episode_returns.add_(torch.stack([env.rewards[name] for name in self.policy_names], dim=1))
        episode_mask = ((self.stage_ids[:, None] == self.episode_start) & done).float()
        episode_counts = torch.stack((torch.ones_like(done), info["task_success"], self.episode_steps), dim=1)
        episode_values = torch.cat((episode_counts, self.episode_returns), dim=1).float()
        self.episode_sums.add_(episode_mask @ episode_values)
        self.episode_start.copy_(torch.where(done, info["stage_after"], self.episode_start))
        self.episode_steps.masked_fill_(done, 0)
        self.episode_returns.masked_fill_(done[:, None], 0)

        actions = info["actions"]
        low, high = env.action_space.low, env.action_space.high
        near_limit = (actions - low).minimum(high - actions) <= 0.01 * (high - low)
        action_sums = torch.stack((actions.mean(dim=0),
                                   (actions - info["previous_actions"]).abs().mean(dim=0),
                                   near_limit.float().mean(dim=0)))
        self.action_sums = action_sums if self.action_sums is None else self.action_sums + action_sums
        self.control_steps += 1

    def write(self, update, env_steps, policies, diagnostics):
        """Publish the current rollout's scalars at the checkpoint step counter."""
        # Transfer only the reduced statistics, together at the iteration boundary.
        terms = self.term_sums if self.term_sums is not None else self.stage_sums[:, :0]
        parts = [self.stage_sums.T, self.episode_sums.T, self.action_sums, terms, *self.failure_sums.values()]
        flat = torch.cat([part.flatten() for part in parts]).cpu()
        stages, episodes, actions, terms, *failures = [
            data.view(part.shape).tolist()
            for data, part in zip(flat.split([part.numel() for part in parts]), parts)
        ]
        failures = dict(zip(self.failure_sums, failures))
        curriculum = self.env.curriculum
        snapshots = (curriculum.snapshot_counts, curriculum.recorded_counts,
                     curriculum.disk_saved_counts, curriculum.disk_loaded_counts)
        samples = self.control_steps * self.env.num_envs
        workers = 1
        if self.distributed is not None:
            rollouts = self.distributed.gather((stages, episodes, actions, terms, failures, snapshots))
            if not self.distributed.is_primary:
                return None
            stages_by_rank, episodes_by_rank, actions_by_rank, terms_by_rank, failures_by_rank, snapshots_by_rank = zip(*rollouts)
            stages = np.sum(stages_by_rank, axis=0).tolist()
            episodes = np.sum(episodes_by_rank, axis=0).tolist()
            # Each worker's action sums are already means over its local batch.
            actions = np.mean(actions_by_rank, axis=0).tolist()
            terms = np.sum(terms_by_rank, axis=0).tolist()
            snapshots = np.sum(snapshots_by_rank, axis=0).tolist()
            failures = {}
            for worker_failures in failures_by_rank:
                for name, counts in worker_failures.items():
                    if name in failures:
                        failures[name] = [a + b for a, b in zip(failures[name], counts)]
                    else:
                        failures[name] = counts
            workers = self.distributed.world_size
            samples *= workers
        self.snapshot_counts, recorded_counts, disk_saved_counts, disk_loaded_counts = snapshots
        stage_data = dict(zip(STAGE_METRICS, stages))
        stage_data.update({f"failure_reason/{name}": counts for name, counts in failures.items()})
        episode_data = dict(zip(self.episode_metrics, episodes))
        now = perf_counter()
        elapsed = max(now - self.iteration_start, 1e-9)
        metrics = {
            "training/update": update,
            "training/env_steps": env_steps,
            "performance/fps": samples / elapsed,
            "performance/control_steps_per_second": self.control_steps / elapsed,
            "performance/physics_steps_per_second": self.control_steps * self.env.decimation / elapsed,
            "performance/sim_seconds_per_wall_second": self.control_steps * self.env.control_dt / elapsed,
            "performance/iteration_seconds": elapsed,
            "performance/elapsed_seconds": now - self.started_at,
            **diagnostics,
        }
        if self.env.device.type == "cuda":
            mib = 1024**2
            metrics.update({
                "performance/cuda_allocated_mib": torch.cuda.memory_allocated(self.env.device) / mib,
                "performance/cuda_reserved_mib": torch.cuda.memory_reserved(self.env.device) / mib,
                "performance/cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(self.env.device) / mib,
            })
        for policy, values in policies.items():
            metrics.update({f"policies/{policy}/{name}": value for name, value in values.items()})

        for stage, count in enumerate(self.snapshot_counts):
            prefix = f"stages/stage_{stage}"
            values = {name: counts[stage] for name, counts in stage_data.items()}
            successes, failures = values["successes"], values["failures"]
            completed = successes + failures
            cumulative = self.stage_totals[stage]
            cumulative[0] += successes
            cumulative[1] += completed
            metrics[f"{prefix}/occupancy"] = values["samples"] / samples
            metrics[f"{prefix}/mean_active_envs"] = values["samples"] / self.control_steps
            metrics[f"{prefix}/completed"] = completed
            metrics[f"{prefix}/completed_total"] = cumulative[1]
            metrics[f"{prefix}/successes_total"] = cumulative[0]
            if completed:
                metrics[f"{prefix}/success_rate"] = successes / completed
                metrics[f"{prefix}/timeout_rate"] = values["timeouts"] / completed
                metrics[f"{prefix}/mean_completed_seconds"] = values["completed_seconds"] / completed
            if successes:
                metrics[f"{prefix}/mean_successful_seconds"] = values["successful_seconds"] / successes
            if cumulative[1]:
                metrics[f"{prefix}/success_rate_cumulative"] = cumulative[0] / cumulative[1]
            for name, value in values.items():
                if name not in ("completed_seconds", "successful_seconds"):
                    metrics[f"{prefix}/{name}"] = value
            snapshot_prefix = f"curriculum/stage_{stage}"
            metrics[f"{snapshot_prefix}/snapshots_in_ram"] = count
            metrics[f"{snapshot_prefix}/snapshots_recorded"] = recorded_counts[stage]
            metrics[f"{snapshot_prefix}/snapshots_saved_to_disk"] = disk_saved_counts[stage]
            metrics[f"{snapshot_prefix}/snapshots_loaded_from_disk"] = disk_loaded_counts[stage]
            if stage:
                capacity = workers * self.env.scenario.snapshot_capacity_per_stage
                metrics[f"{snapshot_prefix}/bank_fill_fraction"] = count / capacity

        for stage, cumulative in enumerate(self.episode_totals):
            all_stages = stage == len(self.stage_totals)
            prefix = "episodes/all" if all_stages else f"episodes/from_stage_{stage}"
            values = {name: sum(counts) if all_stages else counts[stage]
                      for name, counts in episode_data.items()}
            completed, successes = values["completed"], values["successes"]
            cumulative[0] += successes
            cumulative[1] += completed
            metrics[f"{prefix}/completed"] = completed
            metrics[f"{prefix}/successes"] = successes
            metrics[f"{prefix}/completed_total"] = cumulative[1]
            if cumulative[1]:
                metrics[f"{prefix}/success_rate_cumulative"] = cumulative[0] / cumulative[1]
            if completed:
                metrics[f"{prefix}/success_rate"] = successes / completed
                metrics[f"{prefix}/mean_length_steps"] = values["length_steps"] / completed
                metrics[f"{prefix}/mean_length_seconds"] = values["length_steps"] * self.env.control_dt / completed
                for policy in self.policy_names:
                    metrics[f"{prefix}/mean_return/{policy}"] = values[f"return/{policy}"] / completed

        if self.term_stages:
            stage_samples = stage_data["samples"]
            for (name, active_stages), sums in zip(self.term_stages.items(), zip(*terms)):
                prefix = f"reward_terms/{name}"
                mean = sum(sums) / samples
                active_samples = sum(stage_samples[stage] for stage in active_stages)
                metrics[f"{prefix}/all_steps_mean"] = mean
                metrics[f"{prefix}/active_samples"] = active_samples
                if active_samples:
                    metrics[f"{prefix}/active_mean"] = sum(sums) / active_samples
                for stage in active_stages:
                    if stage_samples[stage]:
                        metrics[f"{prefix}/stage_{stage}_mean"] = sums[stage] / stage_samples[stage]
                for policy, weights in self.weights.items():
                    if name in weights:
                        metrics[f"reward_contributions/{policy}/{name}"] = mean * weights[name]

        for metric, values in zip(("mean", "mean_abs_delta", "near_limit_fraction"), actions):
            for name, value in zip(self.env.action_names, values):
                metrics[f"actions/{name}/{metric}"] = value / self.control_steps
        for tag, value in metrics.items():
            self.writer.add_scalar(tag, value, env_steps)
        self.writer.flush()
        return metrics
