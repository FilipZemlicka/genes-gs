"""Chair description. Runtime values are supplied by YAML, not hidden here."""
from utils.config import ROOT


def describe(cfg):
    return {"type": "urdf", "file": str(ROOT / cfg["urdf"]),
            "pose": {"position": cfg["position"], "quaternion": cfg["quaternion"]},
            "options": {"fixed": cfg["fixed"], "scale": cfg["scale"],
                        "merge_fixed_links": False, "batch_fixed_verts": cfg["fixed"]},
            "reset": cfg["reset"]}


def add_to_scene(scene, gs, cfg):
    spec = describe(cfg)
    path = spec["file"]
    if not (ROOT / path).is_file():
        raise FileNotFoundError(path)
    return scene.add_entity(gs.morphs.URDF(file=path, pos=tuple(cfg["position"]),
                            quat=tuple(cfg["quaternion"]), fixed=cfg["fixed"],
                            scale=cfg["scale"], batch_fixed_verts=cfg["fixed"]), name="chair")

