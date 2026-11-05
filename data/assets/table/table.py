"""A procedural table usable before a dedicated URDF/GS model is available."""


def describe(cfg):
    return {"type": "box", "size": cfg["size"],
            "pose": {"position": cfg["position"], "quaternion": cfg["quaternion"]},
            "options": {"fixed": cfg["fixed"]}, "reset": cfg["reset"]}

