"""Earlier PPO/DAgger pipeline: python scripts/train_pipeline.py chairman/legacy/train."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime, timezone
import json
import random
import numpy as np
import torch
import yaml
from utils.config import ROOT, load_config


def run(cfg):
    from env.task_env import TaskEnv  # Historical engine is unnecessary for --print-config.
    if cfg["mode"] != "train" and not cfg["checkpoint"]:
        raise ValueError("Evaluation requires checkpoint=/path/to/checkpoint.pt")
    if cfg["mode"] == "train" and cfg["policy"]["name"] == "dagger" and not cfg["policy"]["dagger"]["teacher_checkpoint"]:
        raise ValueError("DAgger requires policy.dagger.teacher_checkpoint=<PPO checkpoint>")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    root = Path(cfg["output_dir"])
    if not root.is_absolute():
        root = ROOT / root
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = root / f"{cfg['task']['name']}_{cfg['policy']['name']}_{cfg['mode']}_{stamp}"
    output.mkdir(parents=True)
    (output/"config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    with TaskEnv(cfg) as env:
        if cfg["policy"]["name"] == "ppo":
            from policy.ppo.ppo import PPO
            policy = PPO(env, cfg, output)
        else:
            from policy.dagger.dagger import DAgger
            policy = DAgger(env, cfg, output)
        if cfg["checkpoint"]:
            checkpoint = Path(cfg["checkpoint"]).expanduser()
            if not checkpoint.is_absolute():
                checkpoint = ROOT / checkpoint
            policy.load(checkpoint, training=cfg["mode"] == "train")
        print(f"Backend={cfg['env']['backend']} device={env.device} envs={env.num_envs}; output={output}", flush=True)
        if cfg["mode"] == "train":
            print(f"Checkpoint: {policy.train()}")
        else:
            evaluate(env, policy, cfg, output)
    return output


@torch.no_grad()
def evaluate(env, policy, cfg, output):
    import contextlib
    writer = None
    if cfg["mode"] == "eval_video":
        if cfg["env"]["backend"] != "genesis" or env.num_envs != 1:
            raise ValueError("eval_video requires Genesis and env.num_envs=1")
        from utils.video import FFmpegVideoWriter
        camera = cfg["sim"]["camera"]
        writer = FFmpegVideoWriter(output/"genesis.mp4", width=camera["width"], height=camera["height"], fps=round(1/env.control_dt))
    reward_sum, episodes, successes, failures = 0.0, 0, 0, 0
    with writer if writer else contextlib.nullcontext():
        for _ in range(cfg["eval_steps"]):
            _, reward, done, info = env.step(policy.action())
            reward_sum += float(reward.mean())
            episodes += int(done.sum())
            successes += int(info["task_success"].sum())
            failures += int(info["failed"].sum())
            if writer:
                image = np.asarray(env.backend.render_rgb())
                if image.dtype != np.uint8:
                    image = (image*255 if image.max() <= 1 else image).clip(0,255).astype(np.uint8)
                writer.add(image)
    metrics = {"reward_mean": reward_sum/cfg["eval_steps"], "episodes": episodes,
               "successes": successes, "failures": failures, "success_rate": successes/max(episodes,1)}
    (output/"evaluation.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Config relative to configs/, e.g. chairman/legacy/train")
    parser.add_argument("overrides", nargs="*", help="Existing YAML keys: env.num_envs=16")
    parser.add_argument("--print-config", action="store_true", help="Resolve and validate without starting engines")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.print_config:
        print(yaml.safe_dump(cfg, sort_keys=False))
    else:
        run(cfg)


if __name__ == "__main__":
    main()
