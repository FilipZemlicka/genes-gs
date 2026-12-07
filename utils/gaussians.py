"""Gaussian asset discovery and mappings to simulated robot links."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from configs.g1 import G1_GAUSSIAN_STEMS, G1_GAUSSIAN_ALIASES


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
