"""Resolve renderer resources from the physical scene configuration."""
import os
from pathlib import Path
import sys


def cuda_toolkit(scenario, configured):
    value = configured or os.environ.get("CUDA_HOME")
    if value:
        return scenario.resolve_path(value)
    candidates = (Path(sys.prefix) / "targets/x86_64-linux", Path(sys.prefix))
    return next((path for path in candidates if (path / "bin/nvcc").is_file()), None)


def gaussian_scene(scenario, settings):
    assets = {}
    overrides = settings.get("assets", {})
    for asset in scenario.assets:
        spec = overrides.get(asset.name, {})
        gaussian = asset.gaussian
        if gaussian is not None and "gaussian_file" not in spec:
            spec = {
                "gaussian_file": gaussian.file, "pose_link": gaussian.pose_link,
                "position": tuple(value * asset.scale for value in gaussian.pose.position),
                "quaternion": gaussian.pose.quaternion,
                "scale": asset.scale * gaussian.scale,
                **spec,
            }
        if not spec.get("gaussian_file") or not spec.get("pose_link"):
            raise ValueError(f"GS camera needs a Gaussian file and pose_link for asset {asset.name!r}")
        assets[asset.name] = {"scale": asset.scale, **spec,
                              "gaussian_file": str(scenario.resolve_path(spec["gaussian_file"]))}
    room = settings.get("room")
    if room is None:
        model = scenario.room
        room = ({"enabled": True, "gaussian_file": str(scenario.resolve_path(model.gaussian_file)),
                 "position": model.pose.position, "quaternion": model.pose.quaternion, "scale": model.scale}
                if model is not None and model.gaussian_file is not None else {"enabled": False})
    if scenario.robot.gaussian_dir is None:
        raise ValueError("GS camera needs a robot Gaussian directory")
    return {"assets": assets, "room": room,
            "robot": {"gaussian_dir": str(scenario.resolve_path(scenario.robot.gaussian_dir))}}
