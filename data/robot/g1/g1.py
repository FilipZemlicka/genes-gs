"""G1 physical description and its hierarchical action interface."""
from pathlib import Path
import torch
from utils.config import ROOT
from .spec import read_joint_limits
from .controller import HierarchicalG1Controller
from .locomotion import G1LocomotionPolicy


def describe(cfg):
    return {"name": cfg["name"], "urdf": cfg["urdf"],
            "initial_position": cfg["initial_position"], "merge_fixed_links": False,
            "right_hand_link": cfg["right_hand_link"]}


def make_controller(cfg, num_envs, device, control_dt):
    if abs(control_dt - 0.02) > 1e-7:
        raise ValueError("The G1 locomotion model requires dt * decimation = 0.02")
    low, high = read_joint_limits(ROOT / cfg["urdf"])
    scales = torch.tensor(cfg["upper_action_scale"], device=device)
    if scales.numel() != 31:
        raise ValueError("G1 upper_action_scale must have 31 entries")
    locomotion = G1LocomotionPolicy(ROOT / cfg["locomotion_checkpoint"], num_envs, device, control_dt)
    return HierarchicalG1Controller(locomotion, torch.tensor(low, device=device),
                                   torch.tensor(high, device=device), scales, cfg["action_smoothing"])

