"""Reward traces, policy totals and task outcome for the first video episode."""
from math import ceil
from pathlib import Path

import torch


class VideoRewardDiagnostics:
    def __init__(self, reward_manager):
        self.weights = reward_manager.weights
        self.terms = reward_manager.terms
        self.samples = {}
        self.policy_totals = []
        self.outcome = None

    def observe_step(self, env, rewards, elapsed, done):
        if self.outcome is not None:
            return
        info = env.last_step_info
        stage = int(info["stage_before"][0])
        components = env.reward_manager.last_components
        # Transfer both the unweighted terms and the totals returned by the environment together.
        step_values = [value[0] for value in components.values()] + [rewards[policy][0] for policy in self.weights]
        values = torch.stack(step_values).tolist() if step_values else []
        self.samples.setdefault(stage, []).append((elapsed, dict(zip(components, values[:len(components)]))))
        self.policy_totals.append((elapsed, values[len(components):]))
        if done:
            self.outcome = f"{self._end_reason(info)} (stage {stage}, {elapsed:.2f} s)"
        elif bool(info["stage_changed"][0]):
            self.samples.setdefault(int(info["stage_after"][0]), [])

    @staticmethod
    def _end_reason(info):
        if bool(info["task_success"][0]):
            return "Task completed successfully"
        failures = [name for name, mask in info["failure_masks"].items() if bool(mask[0])]
        if bool(info["timed_out"][0]) and "stage_timeout" not in failures:
            failures.append("stage_timeout")
        return " + ".join(name.replace("_", " ") for name in failures) or "Stage failure"

    def write(self, directory, elapsed):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        outcome = self.outcome or f"Video time limit reached at {elapsed:.2f} s while the episode was running"
        if self.policy_totals and self.weights:
            columns = min(3, len(self.weights))
            rows = ceil(len(self.weights) / columns)
            figure = Figure(figsize=(5.4 * columns, 2.8 * rows + .7), constrained_layout=True)
            canvas = FigureCanvasAgg(figure)
            figure.suptitle(f"Total reward per policy · First episode\nEpisode end: {outcome}", fontsize=14)
            axes = figure.subplots(rows, columns, sharex=True, squeeze=False)
            times, totals = zip(*self.policy_totals)
            for index, (policy, axis) in enumerate(zip(self.weights, axes.flat)):
                axis.plot(times, [step[index] for step in totals], color="#24649b", linewidth=1.2,
                          marker="o" if len(times) == 1 else None)
                axis.set_title(policy, loc="left", fontweight="bold")
                axis.grid(alpha=.22)
            for axis in axes.flat[len(self.weights):]:
                axis.set_visible(False)
            figure.supxlabel("Episode time [s]")
            figure.supylabel("Weighted reward per step")
            canvas.print_figure(directory / "policy_totals.png", dpi=140)
            figure.clear()

        for stage, samples in self.samples.items():
            groups = []
            for policy, weights in self.weights.items():
                active = [(name, weight) for name, weight in weights.items()
                          if self.terms[name].stages is None or stage in self.terms[name].stages]
                if active:
                    groups.append((policy, active))

            columns = min(3, max(1, len(groups)))
            rows = [groups[i:i + columns] for i in range(0, len(groups), columns)]
            heights = [max(len(active) for _, active in row) for row in rows]
            height = 2.0 + sum(0.65 + 1.35 * count for count in heights) if samples and groups else 3.0
            figure = Figure(figsize=(5.4 * columns, height), constrained_layout=True)
            canvas = FigureCanvasAgg(figure)
            figure.suptitle(f"Stage {stage} · First episode\nEpisode end: {outcome}", fontsize=14)
            if samples and groups:
                grid = figure.add_gridspec(len(rows), columns, height_ratios=heights)
                times, values = zip(*samples)
                for i, row in enumerate(rows):
                    for j, (policy, active) in enumerate(row):
                        self._plot_policy(figure, grid[i, j], policy, active, times, values)
            else:
                note = "No active rewards for this stage" if samples else "Stage reached without a completed step"
                figure.text(.5, .47, note, ha="center", va="center")
            canvas.print_figure(directory / f"stage_{stage}.png", dpi=140)
            figure.clear()
        return directory

    @staticmethod
    def _plot_policy(figure, slot, policy, active, times, values):
        group = slot.subgridspec(len(active) + 1, 1, height_ratios=[.25] + [1] * len(active))
        heading = figure.add_subplot(group[0])
        heading.set_axis_off()
        heading.text(0, .5, policy, fontsize=12, fontweight="bold", va="center")
        first_axis = None
        for index, (name, weight) in enumerate(active, start=1):
            axis = figure.add_subplot(group[index], sharex=first_axis)
            if first_axis is None:
                first_axis = axis
            axis.plot(times, [step[name] for step in values], color="#24649b", linewidth=1.2,
                      marker="o" if len(times) == 1 else None)
            axis.set_title(f"{name}   (weight {weight:g})", loc="left", fontsize=9)
            axis.set_ylabel("Raw reward", fontsize=8)
            axis.tick_params(labelsize=8, labelbottom=index == len(active))
            axis.grid(alpha=.22)
            if index == len(active):
                axis.set_xlabel("Episode time [s]", fontsize=9)
