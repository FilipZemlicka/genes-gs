from __future__ import annotations

from pathlib import Path

import numpy as np


# The Motrix G1 shadow model folds the fixed head geometry into torso_link. The
# current renderer accepts one PLY per body; torso_with_head.ply was produced in
# an incompatible packed layout, so use the verified torso asset for now.
G1_GAUSSIAN_STEMS: dict[str, str] = {
    "pelvis": "pelvis",
    "left_hip_pitch_link": "left_hip_pitch_link",
    "left_hip_roll_link": "left_hip_roll_link",
    "left_hip_yaw_link": "left_hip_yaw_link",
    "left_knee_link": "left_knee_link",
    "left_ankle_pitch_link": "left_ankle_pitc_linkh",
    "left_ankle_roll_link": "left_ankle_roll_link",
    "right_hip_pitch_link": "right_hip_pitch_link",
    "right_hip_roll_link": "right_hip_roll_link",
    "right_hip_yaw_link": "right_hip_yaw_link",
    "right_knee_link": "right_knee_link",
    "right_ankle_pitch_link": "right_ankle_pitc_linkh",
    "right_ankle_roll_link": "right_ankle_roll_link",
    "waist_yaw_link": "waist_yaw_link",
    "waist_roll_link": "waist_roll_link",
    "torso_link": "torso_link",
    "left_shoulder_pitch_link": "left_shoulder_pitch_link",
    "left_shoulder_roll_link": "left_shoulder_roll_link",
    "left_shoulder_yaw_link": "left_shoulder_yaw_link",
    "left_elbow_link": "left_elbow_link",
    "left_wrist_roll_link": "left_wrist_roll_link",
    "left_wrist_pitch_link": "left_wrist_pitch_link",
    "left_wrist_yaw_link": "left_wrist_yaw_link",
    "right_shoulder_pitch_link": "right_shoulder_pitch_link",
    "right_shoulder_roll_link": "right_shoulder_roll_link",
    "right_shoulder_yaw_link": "right_shoulder_yaw_link",
    "right_elbow_link": "right_elbow_link",
    "right_wrist_roll_link": "right_wrist_roll_link",
    "right_wrist_pitch_link": "right_wrist_pitch_link",
    "right_wrist_yaw_link": "right_wrist_yaw_link",
}


def g1_body_gaussians(gaussian_dir: str | Path) -> dict[str, str]:
    root = Path(gaussian_dir).expanduser().resolve()
    result = {
        link_name: str(root / f"{stem}.ply")
        for link_name, stem in G1_GAUSSIAN_STEMS.items()
    }
    missing = [path for path in result.values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing G1 Gaussian assets: " + ", ".join(missing))
    return result


G1_GAUSSIAN_ALIASES = {
    "head": "torso_link",
    "left_ankle_pitc_linkh": "left_ankle_pitch_link",
    "right_ankle_pitc_linkh": "right_ankle_pitch_link",
}


def collect_upstream_g1_gaussians(
    model, gaussian_dir: str | Path, pose_link_names=None
) -> tuple[dict[str, str], dict[str, str]]:
    """Collect assets using the convention from GS-Playground's G1 demo.

    Gaussian object names stay unique, allowing both ``head`` and
    ``torso_link`` to use the same ``torso_link`` rigid pose.
    """

    root = Path(gaussian_dir).expanduser().resolve()
    link_names = set(model.link_names if pose_link_names is None else pose_link_names)
    gaussians: dict[str, str] = {}
    gaussian_links: dict[str, str] = {}
    for ply in sorted(root.glob("*.ply")):
        gaussian_name = ply.stem
        link_name = (
            gaussian_name
            if gaussian_name in link_names
            else G1_GAUSSIAN_ALIASES.get(gaussian_name)
        )
        if link_name in link_names:
            gaussians[gaussian_name] = str(ply)
            gaussian_links[gaussian_name] = link_name
    if not gaussians:
        raise RuntimeError(f"No compatible G1 Gaussian assets found in {root}")
    return gaussians, gaussian_links


def apply_pose_driven_gaussian_links(renderer, gaussian_links: dict[str, str]) -> list[str]:
    """Map Gaussian objects to externally supplied poses, including non-Motrix links."""

    objects_info = []
    linked_names = []
    for gaussian_name, link_name in gaussian_links.items():
        if gaussian_name not in renderer.gaussian_start_indices:
            continue
        objects_info.append(
            (
                gaussian_name,
                renderer.gaussian_start_indices[gaussian_name],
                renderer.gaussian_end_indices[gaussian_name],
            )
        )
        linked_names.append(link_name)
    if not objects_info:
        raise RuntimeError("No Gaussian objects could be linked to external poses")
    renderer.set_objects_mapping(objects_info)
    return linked_names


def apply_gaussian_links(renderer, model, gaussian_links: dict[str, str]) -> list[str]:
    """Apply GS-Playground's many-Gaussians-to-one-link mapping."""

    link_ids = {name: index for index, name in enumerate(model.link_names)}
    objects_info = []
    linked_names = []
    body_ids = []
    for gaussian_name, link_name in gaussian_links.items():
        if gaussian_name not in renderer.gaussian_start_indices:
            continue
        objects_info.append(
            (
                gaussian_name,
                renderer.gaussian_start_indices[gaussian_name],
                renderer.gaussian_end_indices[gaussian_name],
            )
        )
        linked_names.append(link_name)
        body_ids.append(link_ids[link_name])

    if not objects_info:
        raise RuntimeError("No Gaussian objects could be linked to the Motrix G1 model")
    renderer.gs_idx_start = np.asarray([start for _, start, _ in objects_info])
    renderer.gs_idx_end = np.asarray([end for _, _, end in objects_info])
    renderer.gs_body_ids = np.asarray(body_ids)
    renderer.set_objects_mapping(objects_info)
    return linked_names
