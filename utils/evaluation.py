"""One episode per parallel world, checkpoint summaries, CSVs and six plots."""
import csv
import re
from pathlib import Path

import numpy as np
import torch


def discover_checkpoints(directory, pattern="checkpoint_*.pt"):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {directory}")
    paths = []
    for path in directory.glob(pattern):
        match = re.search(r"(\d+)$", path.stem)
        if path.is_file() and match:
            paths.append((int(match.group(1)), path))
    paths.sort(key=lambda item: (item[0], item[1].name))
    if not paths:
        raise FileNotFoundError(f"No numbered checkpoints matching {pattern!r} in {directory}")
    return paths


def chair_xy(state):
    chair = state.assets["chair"]
    return chair.links.position[:, chair.links.names.index("base_link"), :2]


def aggregate_rewards(rewards, method):
    if method in rewards:
        return rewards[method]
    total = torch.stack(list(rewards.values())).sum(0)
    if method == "sum":
        return total
    if method == "mean":
        return total/len(rewards)
    raise ValueError(f"Unknown reward aggregation {method!r}")


@torch.no_grad()
def evaluate_checkpoint(env, policy, settings, checkpoint, x_step):
    """Count each selected world exactly once, including optional capped failures."""
    count = min(settings["episodes"], env.num_envs)
    if count != settings["episodes"]:
        print(f"Evaluation episodes capped at num_envs={count}", flush=True)
    obs, _ = env.reset(stage0_only=True)
    initial_xy = chair_xy(env.state).clone()
    n, device = env.num_envs, env.device
    selected = torch.arange(n, device=device) < count
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    successes = torch.zeros_like(finished)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    stage_steps = torch.zeros(n, env.scenario.num_stages, dtype=torch.long, device=device)
    end_stage = torch.zeros(n, dtype=torch.long, device=device)
    displacement = torch.zeros(n, device=device)
    totals = torch.zeros(n, device=device)
    per_policy = {name: torch.zeros(n, device=device) for name in policy.models}
    for _ in range(settings["total_step_cap"]):
        running = selected & ~finished
        if not running.any():
            break
        stages = env.state.stage.clone()
        ids = running.nonzero().flatten()
        stage_steps[ids, stages[ids]] += 1
        end_stage[ids] = stages[ids]
        actions, _ = policy.act(obs, deterministic=True)
        actions[~running] = 0.
        obs, rewards = env.step(actions)
        info = env.last_step_info
        totals[running] += aggregate_rewards(rewards, settings["reward_aggregation"])[running]
        for name, value in rewards.items():
            per_policy[name][running] += value[running]
        lengths[running] += 1
        # Exact completed-step poses, including terminal movement; auto-reset poses are excluded.
        displacement[running] = torch.linalg.vector_norm(chair_xy(info["reward_state"])[running]-initial_xy[running], dim=-1)
        ended = running & info["done"]
        successes[ended] = info["task_success"][ended]
        finished |= ended
    included = selected if settings["count_timeouts_as_failures"] else selected & finished
    rows = []
    ids = included.nonzero().flatten().tolist()
    for episode, i in enumerate(ids, 1):
        row = dict(checkpoint=checkpoint, x_step=x_step, episode_index=episode, env_id=i,
                   episode_reward=float(totals[i]), episode_length=int(lengths[i]),
                   success=int(successes[i]), end_stage=int(end_stage[i]),
                   chair_displacement_xy=float(displacement[i]),
                   capped=int(not finished[i]))
        row.update({f"stage_{sid}_steps": int(stage_steps[i,sid]) for sid in range(env.scenario.num_stages)})
        row.update({f"reward_{name}": float(values[i]) for name,values in per_policy.items()})
        rows.append(row)
    summary = dict(checkpoint=checkpoint, x_step=x_step)
    for source, label in (("episode_reward", "reward"), ("episode_length", "length"),
                          ("chair_displacement_xy", "chair_displacement_xy")):
        values = np.array([row[source] for row in rows], dtype=float)
        summary[f"mean_{label}"] = float(values.mean()) if len(values) else 0.
        summary[f"std_{label}"] = float(values.std()) if len(values) else 0.
        if label != "chair_displacement_xy":
            summary[f"var_{label}"] = float(values.var()) if len(values) else 0.
    summary.update(success_count=sum(row["success"] for row in rows),
                   success_rate=sum(row["success"] for row in rows)/len(rows) if rows else 0.,
                   episodes_evaluated=len(rows), requested_eval_episodes=count)
    for sid in range(env.scenario.num_stages):
        summary[f"mean_stage_{sid}_steps"] = sum(row[f"stage_{sid}_steps"] for row in rows)/len(rows) if rows else 0.
        summary[f"end_stage_{sid}_count"] = sum(row["end_stage"]==sid for row in rows)
    for name in per_policy:
        summary[f"mean_reward_{name}"] = sum(row[f"reward_{name}"] for row in rows)/len(rows) if rows else 0.
    return summary, rows


def write_evaluation(output, summaries, episodes, num_stages, task, *, algorithm="PPO", prefix="eval_ppo"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in ((f"{prefix}_summary.csv", summaries), (f"{prefix}_episodes.csv", episodes)):
        fields = list(rows[0]) if rows else ["checkpoint", "x_step", "episode_index", "env_id", "episode_reward", "episode_length", "success", "end_stage", "chair_displacement_xy"]
        with (output/filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    steps = np.array([row["x_step"] for row in summaries])
    def column(name):
        return np.array([row[name] for row in summaries])
    for metric, title, ylabel, filename in (
        ("reward", "Average Reward", "Average Reward", "reward_plot"),
        ("length", "Average Episode Length", "Average Steps per Episode", "length_plot"),
        ("chair_displacement_xy", "Chair Displacement", "Chair displacement in XY plane [m]", "chair_displacement_plot"),
    ):
        fig, ax = plt.subplots(figsize=(10,5))
        mean, std = column(f"mean_{metric}"), column(f"std_{metric}")
        ax.plot(steps, mean, marker="o", label=f"Mean {metric}")
        ax.fill_between(steps, mean-std, mean+std, alpha=.2, label="±1 std")
        ax.set(title=f"{algorithm} Evaluation - {title} ({task})", xlabel="Training Steps", ylabel=ylabel)
        ax.grid(True); ax.legend(); fig.tight_layout()
        fig.savefig(output/f"{prefix}_{filename}.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(steps, column("success_rate"), marker="o", label="Success rate")
    ax.set(title=f"{algorithm} Evaluation - Success Rate ({task})", xlabel="Training Steps", ylabel="Success Rate", ylim=(-.05,1.05))
    ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig(output/f"{prefix}_success_plot.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(12,len(steps)*.7),6))
    x, bottom = np.arange(len(steps)), np.zeros(len(steps))
    for sid in range(num_stages):
        heights = column(f"mean_stage_{sid}_steps")
        ax.bar(x, heights, bottom=bottom, label=f"Stage {sid}")
        bottom += heights
    offset = max(5., .03*float(bottom.max()))
    for i, rate in enumerate(column("success_rate")):
        ax.text(i,bottom[i]+offset,f"{'✓' if rate > 0 else '✗'} {rate:.0%}",ha="center",fontsize=9)
    ax.set(title=f"{algorithm} Evaluation - Episode Length Split by Stage ({task})", xlabel="Training Steps / Checkpoint", ylabel="Average Steps per Episode", ylim=(0,float(bottom.max())+4*offset))
    ax.set_xticks(x, [str(s) for s in steps],rotation=45,ha="right")
    ax.legend(title="Stage"); ax.grid(axis="y",alpha=.3); fig.tight_layout()
    fig.savefig(output/f"{prefix}_stage_stacked_bar.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5))
    for sid in range(num_stages):
        ax.plot(steps,column(f"end_stage_{sid}_count"),marker="o",label=f"Stage {sid}")
    ax.plot(steps,column("success_count"),marker="o",linestyle="--",linewidth=2.5,label="Task success")
    ax.set(title=f"{algorithm} Evaluation - Number of Environments Ending in Each Stage ({task})", xlabel="Training Steps / Checkpoint", ylabel="Number of environments", ylim=(0,max(column("requested_eval_episodes"))+1))
    ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig(output/f"{prefix}_end_stage_counts_plot.png"); plt.close(fig)
