"""YAML composition and strict command-line overrides, independent of cwd."""
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AttributeDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def as_attributes(value):
    if isinstance(value, dict):
        return AttributeDict({k: as_attributes(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_attributes(v) for v in value]
    return value



def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def read_yaml_config(name, overrides=()):
    import yaml
    config_root = ROOT / "configs"
    def read(path, stack=()):
        path = path.resolve()
        if not path.is_relative_to(config_root) or path in stack:
            raise ValueError(f"Invalid/cyclic config include: {path}")
        with path.open() as handle:
            current = yaml.safe_load(handle) or {}
        if not isinstance(current, dict) or not isinstance(current.get("extends", []), list):
            raise ValueError(f"Config must be a mapping with an optional extends list: {path}")
        result = {}
        for parent in current.pop("extends", []):
            result = merge(result, read(config_root / parent, (*stack, path)))
        return merge(result, current)
    name = str(name)
    cfg = read(config_root / f"{name.removesuffix('.yaml')}.yaml")
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Expected key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise ValueError(f"Unknown configuration key: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"Unknown configuration key: {key}")
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(name, overrides=()):
    cfg = read_yaml_config(name, overrides)
    validate(cfg)
    return cfg


def validate(cfg):
    import math
    def positive_integer(value, key):
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")

    def finite_positive(value, key):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")

    if cfg["mode"] not in {"train", "eval", "eval_video"}:
        raise ValueError("mode must be train, eval or eval_video")
    if cfg["task"]["name"] not in {"chairman", "reach"}:
        raise ValueError("Unknown task")
    if cfg["policy"]["name"] not in {"ppo", "dagger"}:
        raise ValueError("Available policies: ppo, dagger. GRPO is not implemented yet.")
    if cfg["env"]["backend"] not in {"genesis", "tensor"}:
        raise ValueError("env.backend must be genesis or tensor")
    if cfg["env"]["action_mode"] not in {"hierarchical", "joint_positions"}:
        raise ValueError("env.action_mode must be hierarchical or joint_positions")
    for key in ("num_envs", "max_episode_steps"):
        positive_integer(cfg["env"][key], f"env.{key}")
    finite_positive(cfg["sim"]["dt"], "sim.dt")
    positive_integer(cfg["sim"]["decimation"], "sim.decimation")
    positive_integer(cfg["eval_steps"], "eval_steps")
    finite_positive(cfg["env"]["joint_action_scale"], "env.joint_action_scale")
    stages = cfg["task"]["stages"]
    if not stages or any(s["timeout_steps"] < 1 or s["hold_steps"] < 1 or s["success_distance"] <= 0 for s in stages):
        raise ValueError("At least one valid task stage is required")
    for stage in stages:
        if stage["metric"] not in {"base_xy", "hand", "chair_xy"}:
            raise ValueError(f"Unknown stage metric: {stage['metric']}")
        if len(stage["target_offset"]) != 3 or not all(math.isfinite(v) for v in stage["target_offset"]):
            raise ValueError("Each stage needs a finite 3D target_offset")
    if cfg["task"]["target_frame"] not in {"chair", "world"}:
        raise ValueError("task.target_frame must be chair or world")
    if not cfg["assets"]["chair"]["enabled"] and (cfg["task"]["target_frame"] == "chair" or any(s["metric"] == "chair_xy" for s in stages)):
        raise ValueError("This task requires an enabled chair asset")
    low, high = cfg["task"]["target_noise"]["low"], cfg["task"]["target_noise"]["high"]
    if len(low) != 3 or len(high) != 3 or any(not math.isfinite(a) or not math.isfinite(b) or a > b for a,b in zip(low, high)):
        raise ValueError("task.target_noise needs ordered finite 3D low/high bounds")
    curriculum = cfg["reset_curriculum"]
    if not 1 <= curriculum["min_snapshots"] <= curriculum["capacity_per_stage"]:
        raise ValueError("Require 1 <= min_snapshots <= capacity_per_stage")
    if not 0 <= curriculum["latest_stage_probability"] <= 1:
        raise ValueError("latest_stage_probability must lie in [0, 1]")
    if cfg["env"]["backend"] == "tensor" and cfg["rendering"]["enabled"]:
        raise ValueError("GS rendering requires the physical Genesis backend")
    for key in ("iterations", "rollout_steps", "epochs", "minibatch_size", "save_interval"):
        positive_integer(cfg["policy"][key], f"policy.{key}")
    for key in ("learning_rate", "initial_std", "max_grad_norm"):
        finite_positive(cfg["policy"][key], f"policy.{key}")
    for key in ("gamma", "gae_lambda"):
        if not 0 <= cfg["policy"][key] <= 1:
            raise ValueError(f"policy.{key} must lie in [0, 1]")
    if not 0 < cfg["policy"]["clip_ratio"] < 1:
        raise ValueError("policy.clip_ratio must lie in (0, 1)")
    if not cfg["policy"]["hidden_dims"]:
        raise ValueError("policy.hidden_dims must not be empty")
    for size in cfg["policy"]["hidden_dims"]:
        positive_integer(size, "policy.hidden_dims entry")
    positive_integer(cfg["policy"]["dagger"]["buffer_capacity"], "policy.dagger.buffer_capacity")
    for key in ("beta", "beta_decay"):
        if not 0 <= cfg["policy"]["dagger"][key] <= 1:
            raise ValueError(f"policy.dagger.{key} must lie in [0, 1]")
    for key in ("width", "height", "compile_jobs"):
        positive_integer(cfg["rendering"][key], f"rendering.{key}")
    finite_positive(cfg["rendering"]["timeout_seconds"], "rendering.timeout_seconds")

