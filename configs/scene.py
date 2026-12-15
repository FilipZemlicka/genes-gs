"""Resolve named scene models with optional per-run overrides."""
from dataclasses import replace
from importlib import import_module

from core import AssetConfig, GaussianAssetConfig, Pose, RobotConfig, RoomConfig


def _profile(kind, model, config_type):
    if not isinstance(model, str) or not model.isidentifier():
        raise ValueError(f"Invalid {kind} model name: {model!r}")
    module = f"configs.{kind}.{model}"
    if kind != "robots":
        module += f".{model}"
    try:
        config = import_module(module).CONFIG
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(f"{exc.name}."):
            raise ValueError(f"Unknown {kind} model {model!r}; expected {module.replace('.', '/')}.py") from exc
        raise
    if not isinstance(config, config_type):
        raise ValueError(f"{module}.CONFIG must be a {config_type.__name__}")
    return config


def robot_config(model):
    return _profile("robots", model, RobotConfig)


def room_config(model):
    return None if model is None else _profile("rooms", model, RoomConfig)


def asset_config(name, spec):
    options = {"model": spec} if isinstance(spec, str) else dict(spec)
    model = options.pop("model", None)
    asset = _profile("assets", model, AssetConfig) if model is not None else AssetConfig(name=name)
    if options.get("file") is None:
        options.pop("file", None)
    if "pose" in options:
        options["pose"] = replace(asset.pose, **{key: tuple(value) for key, value in options["pose"].items()})
    if isinstance(options.get("gaussian"), dict):
        gaussian = dict(options["gaussian"])
        if "pose" in gaussian:
            pose = asset.gaussian.pose if asset.gaussian else Pose()
            gaussian["pose"] = replace(pose, **{key: tuple(value) for key, value in gaussian["pose"].items()})
        options["gaussian"] = (replace(asset.gaussian, **gaussian) if asset.gaussian else
                               GaussianAssetConfig(**gaussian))
    return replace(asset, name=name, **options)
