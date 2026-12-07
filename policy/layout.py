"""Shared action partition and observation selection for six Chairman policies."""
import torch
from configs.g1 import G1_JOINT_NAMES, UPPER_JOINT_NAMES, LEG_JOINT_NAMES


ACTION_GROUPS = {
    "right_arm": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("right_") and "hand_" not in n),
    "right_fingers": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("right_hand_")),
    "left_arm": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("left_") and "hand_" not in n),
    "left_fingers": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("left_hand_")),
    "waist": tuple(n for n in UPPER_JOINT_NAMES if n.startswith("waist_")),
    "walking": ("vx", "vy", "yaw_rate"),
}


def observation_fields(config):
    """Union needed by ChairmanEnv; each policy then selects its own components."""
    fields = []
    for supplied in config["policies"].values():
        cfg = {**config.get("defaults", {}), **supplied}
        for key in ("observations", "critic_observations"):
            for item in cfg.get(key, []):
                field = item if isinstance(item, str) else item["field"]
                if field not in fields:
                    fields.append(field)
    return tuple(fields)

def observation_indices(env, owner, fields):
    if not isinstance(fields, list) or not fields:
        raise ValueError("observations must be a nonempty list")
    result = []
    for item in fields:
        field = item if isinstance(item, str) else item["field"]
        if field not in env.observation_slices:
            raise ValueError(f"{owner}: observation {field!r} is absent from ChairmanEnv.observation_fields")
        span = env.observation_slices[field]
        if isinstance(item, str):
            result.extend(range(span.start, span.stop))
            continue
        group = item.get("group", owner)
        names = LEG_JOINT_NAMES if group == "legs" else ACTION_GROUPS.get(group)
        if names is None:
            raise ValueError(f"Unknown observation joint group {group!r}")
        if field in ("joint_position", "joint_velocity"):
            order = G1_JOINT_NAMES
        elif field == "previous_action":
            order = env.action_names
        else:
            raise ValueError("Group selection supports joint_position, joint_velocity, previous_action")
        if any(n not in order for n in names):
            raise ValueError(f"{group} is not a joint group for {field}")
        result.extend(span.start+order.index(n) for n in names)
    if len(set(result)) != len(result):
        raise ValueError(f"{owner}: duplicate observation components")
    return torch.tensor(result, device=env.device, dtype=torch.long)
