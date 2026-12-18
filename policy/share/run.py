"""Configuration and entry points for the shared Chairman teacher."""
from copy import deepcopy
from math import isfinite
import os
from pathlib import Path

from policy.layout import ACTION_GROUPS
from utils.evaluation import discover_checkpoints
from utils.experiment import load_run_config, project_path
from policy.skrl.run import run as run_teacher


def load_config(name, overrides=()):
    cfg = load_run_config(name, overrides)
    policy = cfg["policy"]
    if policy["name"] != "chairman_share" or set(policy["head_hidden_dims"]) != set(ACTION_GROUPS):
        raise ValueError("Shared Chairman requires one head for each action group")
    observations = policy["observations"]
    if not isinstance(observations, list) or not observations or any(not isinstance(field, str) for field in observations):
        raise ValueError("policy.observations must list simulator observation fields")
    if len(set(observations)) != len(observations):
        raise ValueError("policy.observations must be unique")
    for widths in (policy["actor_hidden_dims"], policy["critic_hidden_dims"], *policy["head_hidden_dims"].values()):
        if not isinstance(widths, list) or not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("Hidden dimensions must be positive integers")
    if len(policy["actor_hidden_dims"]) < 2:
        raise ValueError("The actor trunk must have at least two hidden layers")
    if policy["activation"] not in ("elu", "relu", "tanh", "silu"):
        raise ValueError("Unsupported policy activation")
    if type(cfg.get("debug", False)) is not bool:
        raise ValueError("debug must be boolean")
    control = policy.get("control", {})
    if not isinstance(control, dict) or set(control) - {"pd_profile", "action_rate_limits"}:
        raise ValueError("policy.control accepts pd_profile and action_rate_limits")
    if control.get("pd_profile") not in (None, "unitree_rl_lab"):
        raise ValueError("policy.control.pd_profile must be unitree_rl_lab or null")
    ppo = policy["ppo"]
    for key in ("learning_epochs", "mini_batches"):
        if type(ppo[key]) is not int or ppo[key] < 1:
            raise ValueError(f"policy.ppo.{key} must be a positive integer")
    for key, value in (("initial_std", policy["initial_std"]), *ppo.items()):
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"{key} must be finite")
    if min(policy["initial_std"], ppo["learning_rate"], ppo["grad_norm_clip"]) <= 0:
        raise ValueError("initial_std, learning_rate and grad_norm_clip must be positive")
    if not (0 <= ppo["discount_factor"] <= 1 and 0 <= ppo["gae_lambda"] <= 1 and 0 < ppo["ratio_clip"] < 1):
        raise ValueError("Invalid PPO discount, GAE lambda or ratio clip")
    if min(ppo["value_loss_scale"], ppo["entropy_loss_scale"]) < 0:
        raise ValueError("PPO loss scales must be non-negative")
    if "distributed" in cfg:
        from policy.skrl.distributed import validate_config

        validate_config(cfg)
    if cfg["mode"] == "train":
        rollout = cfg["training"]["rollout_steps"]
        worlds = cfg["environment"]["num_envs"] // cfg.get("distributed", {}).get("num_gpus", 1)
        if rollout < 2 or (rollout * worlds) % ppo["mini_batches"]:
            raise ValueError("Use rollout_steps >= 2 and a rollout size per GPU divisible by policy.ppo.mini_batches")
    return cfg


def _resolve_evaluation(cfg):
    config = deepcopy(cfg)
    settings = config["evaluation"]
    video = config.get("video", {})
    requested = video.get("checkpoint")
    if requested and Path(requested).expanduser().is_absolute():
        settings["model_directory"] = str(Path(requested).expanduser().parent)
    if not settings["model_directory"]:
        root = project_path(config["output_directory"])
        candidates = [(path.stat().st_mtime_ns, path.parent) for run in root.iterdir() if run.is_dir()
                      for path in run.glob(settings["checkpoint_pattern"]) if path.is_file()] if root.is_dir() else []
        if not candidates:
            raise FileNotFoundError(f"No shared teacher checkpoints in {root}")
        settings["model_directory"] = str(max(candidates)[1])
    if video and not requested:
        checkpoints = discover_checkpoints(project_path(settings["model_directory"]), settings["checkpoint_pattern"])
        video["checkpoint"] = checkpoints[-1][1].name
    return config


# Import after the distributed runner assigns each process its visible CUDA device.
def _environment(*args, **kwargs):
    from env.chairman_env_share import ChairmanEnvShare
    return ChairmanEnvShare(*args, **kwargs)


def _policy(*args, **kwargs):
    from .ppo import SharedPPO
    return SharedPPO(*args, **kwargs)


def _metadata(path):
    from .ppo import checkpoint_metadata
    return checkpoint_metadata(path)


def run(cfg, *, config_name="chairman_share/big_train", overrides=(), env_factory=None):
    if "distributed" in cfg and int(os.environ.get("WORLD_SIZE", "1")) == 1:
        from policy.skrl.distributed import launch

        raise SystemExit(launch(config_name, overrides, cfg["distributed"]["num_gpus"], entrypoint="main.py"))
    if cfg["mode"] != "train" and not cfg.get("debug", False):
        cfg = _resolve_evaluation(cfg)
    return run_teacher(cfg, env_factory=env_factory or _environment,
                       policy_factory=_policy, read_checkpoint=_metadata)
