"""Joint ownership and actuator parameters for the 43-DoF G1 with hands."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import torch


LEG_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)

UPPER_JOINT_NAMES = (
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint", "left_hand_middle_1_joint",
    "left_hand_index_0_joint", "left_hand_index_1_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
)

G1_JOINT_NAMES = LEG_JOINT_NAMES + UPPER_JOINT_NAMES
LEG_DEFAULTS = (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2


def read_joint_limits(urdf: str | Path) -> tuple[tuple[float, ...], tuple[float, ...]]:
    root = ET.parse(Path(urdf)).getroot()
    joints = {node.attrib["name"]: node for node in root.findall("joint")}
    lower, upper = [], []
    for name in G1_JOINT_NAMES:
        limit = joints[name].find("limit")
        if limit is None:
            raise ValueError(f"Joint {name!r} has no limit in {urdf}")
        lower.append(float(limit.attrib["lower"]))
        upper.append(float(limit.attrib["upper"]))
    return tuple(lower), tuple(upper)


def actuator_parameters(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return gains and symmetric torque limits in ``G1_JOINT_NAMES`` order."""
    kp, kd, effort = [], [], []
    for name in G1_JOINT_NAMES:
        if "knee" in name:
            values = (150.0, 4.0, 139.0)
        elif "hip_roll" in name:
            values = (100.0, 2.0, 139.0)
        elif "hip_" in name:
            values = (100.0, 2.0, 88.0)
        elif "ankle" in name:
            values = (40.0, 2.0, 50.0)
        elif "waist" in name:
            values = (300.0, 3.0, 88.0)
        elif "shoulder_pitch" in name or "shoulder_roll" in name:
            values = (100.0, 2.0, 25.0)
        elif "shoulder_yaw" in name or "elbow" in name:
            values = (50.0, 2.0, 25.0)
        elif "wrist" in name:
            values = (20.0, 1.0, 20.0)
        elif "thumb_0" in name:
            values = (5.0, 0.5, 2.45)
        else:
            values = (5.0, 0.5, 1.4)
        kp.append(values[0]); kd.append(values[1]); effort.append(values[2])
    return tuple(torch.tensor(x, device=device) for x in (kp, kd, effort))
