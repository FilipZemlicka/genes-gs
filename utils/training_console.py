"""Compact terminal progress for both Chairman training runners."""

import os
import shutil
import sys
from collections import defaultdict, deque
from time import perf_counter


class _RolloutConsole:
    def __init__(self, iterations):
        self.iterations = iterations
        self.started_at = perf_counter()
        self.lines = 0
        self.policy_history = defaultdict(lambda: deque(maxlen=10))

    def _progress(self, iteration, now):
        remaining = round(round(now - self.started_at) * (self.iterations - iteration) / iteration)
        eta = f"{remaining // 3600:02d}:{remaining // 60 % 60:02d}:{remaining % 60:02d}"
        return f"Rollout {iteration:,}/{self.iterations:,} ({iteration / self.iterations:.1%})", eta

    def _policy_rows(self, policies, columns):
        lines = [
            "Policy deltas vs. mean of previous 10 rollouts",
            f"{'Policy':<15}" + "".join(f"{label:>20}" for _, label in columns),
            "-" * (15 + 20 * len(columns)),
        ]
        for name, row in policies.items():
            cells = []
            for key, _ in columns:
                if key not in row:
                    cells.append("-")
                    continue
                value = row[key]
                history = self.policy_history[name, key]
                delta = f"{value - sum(history) / len(history):+.3g}" if history else "-"
                cells.append(f"{value:.4g} ({delta})")
                history.append(value)
            lines.append(f"{name:<15}" + "".join(f"{cell:>20}" for cell in cells))
        return lines

    def _display(self, iteration, lines, checkpoint):
        if checkpoint:
            lines.extend(("", f"Last checkpoint {checkpoint.name}"))

        terminal = shutil.get_terminal_size()
        live = (sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
                and terminal.columns > max(map(len, lines))
                and terminal.lines > max(self.lines, len(lines)))
        if live:
            if self.lines:
                sys.stdout.write(f"\x1b[{self.lines}F\x1b[J")
            print("\n".join(lines), flush=True)
            self.lines = len(lines)
        else:
            self.lines = 0
            if iteration == 1 or iteration == self.iterations or iteration % 50 == 0:
                print("\n".join(lines), flush=True)


class TrainingConsole(_RolloutConsole):
    def __init__(self, iterations, env_steps):
        super().__init__(iterations)
        self.previous_time = self.started_at
        self.previous_steps = env_steps

    def update(self, iteration, record, *, telemetry=None, snapshots=(), checkpoint=None):
        now = perf_counter()
        steps = record["env_steps"]
        telemetry = telemetry or {}
        fps = telemetry.get("performance/fps", (steps - self.previous_steps) / max(now - self.previous_time, 1e-9))
        self.previous_time, self.previous_steps = now, steps
        progress, eta = self._progress(iteration, now)
        policies = record["policies"]
        columns = [("reward_mean", "Reward"), ("loss", "Loss"),
                   ("policy_loss", "Actor loss"), ("value_loss", "Critic loss")]
        columns = [(key, label) for key, label in columns if any(key in row for row in policies.values())]
        lines = [
            f"{progress} | Update {record['update']:,}",
            f"Steps {steps:,} | FPS {fps:,.0f} | ETA {eta}",
            *self._policy_rows(policies, columns),
        ]

        if snapshots:
            headings = ("Active avg", "Completed", "Success", "Timeouts", "Snapshots")
            lines.extend(("", f"{'Stage':<15}" + "".join(f"{label:>12}" for label in headings), "-" * 75))
            for stage, count in enumerate(snapshots):
                prefix = f"stages/stage_{stage}"
                completed = telemetry.get(f"{prefix}/completed")
                rate = telemetry.get(f"{prefix}/success_rate")
                timeouts = telemetry.get(f"{prefix}/timeouts")
                active = telemetry.get(f"{prefix}/mean_active_envs")
                cells = (f"{active:,.1f}" if active is not None else "-",
                         f"{completed:,.0f}" if completed is not None else "-",
                         f"{rate:.1%}" if rate is not None else "-",
                         f"{timeouts:,.0f}" if timeouts is not None else "-", f"{count:,}")
                lines.append(f"{stage:<15}" + "".join(f"{value:>12}" for value in cells))
        self._display(iteration, lines, checkpoint)


class DAggerConsole(_RolloutConsole):
    def __init__(self, iterations, env_steps, policy_names):
        super().__init__(iterations)
        self.previous_steps = env_steps
        self.policy_names = tuple(policy_names)

    def update(self, iteration, record, *, collection_seconds, checkpoint=None):
        steps = record["env_steps"]
        transitions = steps - self.previous_steps
        self.previous_steps = steps
        progress, eta = self._progress(iteration, perf_counter())
        teacher = record["teacher_fraction"]
        losses = record["head_mse"]
        policies = {name: {"mse": losses[name]} if name in losses else {} for name in self.policy_names}
        policies["Mean"] = {"mse": record["imitation_loss"]} if "imitation_loss" in record else {}
        lines = [
            f"DAgger {progress} | Iteration {record['iteration']:,}",
            f"Steps {steps:,} | Replay {record['samples']:,} | ETA {eta}",
            f"Beta {record['beta']:.1%} | Teacher {teacher:.1%} | Student {1 - teacher:.1%}",
            f"Collect {transitions / max(collection_seconds, 1e-9):,.0f} steps/s"
            f" | Total {transitions / max(record['seconds'], 1e-9):,.0f} steps/s"
            f" | {record['seconds']:.2f} s",
            "",
            *self._policy_rows(policies, [("mse", "MSE")]),
        ]
        self._display(iteration, lines, checkpoint)
