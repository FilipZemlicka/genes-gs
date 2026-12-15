"""Run inside GS-Playground's Python. Physics stays in the Genesis process."""
import contextlib
import json
from pathlib import Path
import sys
import numpy as np


def main():
    directory = Path(sys.argv[1])
    cfg = json.loads((directory/"config.json").read_text())
    renderer = None
    pose_order = None
    print("READY", flush=True)
    for command in sys.stdin:
        if command.strip() == "STOP":
            break
        if command.strip() != "RENDER":
            raise ValueError(f"Unknown bridge command: {command!r}")
        with contextlib.redirect_stdout(sys.stderr):
            from gaussian_renderer import GSRenderer
            from utils.gaussians import collect_upstream_g1_gaussians, apply_pose_driven_gaussian_links
            from data.rooms.room.room import describe as room_description
            from bridge.pose_bridge import camera_matrix
            from utils.config import ROOT
            from utils.modules import integration
            data = np.load(directory/"poses.npz", allow_pickle=False)
            names = data["names"].tolist()
            if renderer is None:
                gaussians, links = collect_upstream_g1_gaussians(None, ROOT/cfg["robot"]["gaussian_dir"], names)
                for name in cfg["assets"]:
                    if "asset:"+name not in names:
                        continue
                    asset = cfg["assets"][name]
                    file = asset.get("gaussian_file")
                    if not file or not (ROOT/file).is_file():
                        raise FileNotFoundError(f"Visual observation requires a GS model for asset {name}")
                    gaussians["asset:"+name] = str(ROOT/file)
                    links["asset:"+name] = "asset:"+name
                if cfg["room"]["enabled"]:
                    room = room_description(cfg["room"])
                    gaussians["background"] = room["file"]
                renderer = GSRenderer(gaussians)
                transform = integration("gs-playground/gaussian_transform.py").transform_gaussian_object
                if cfg["room"]["enabled"]:
                    transform(renderer, "background", room["position"], room["quaternion"], room["scale"])
                for name, asset in cfg["assets"].items():
                    key = "asset:" + name
                    if key in gaussians:
                        transform(renderer, key, asset.get("position", (0, 0, 0)),
                                  asset.get("quaternion", (1, 0, 0, 0)), asset.get("scale", 1.0))
                # Cache points in the simulated link frame before applying each world's live pose.
                renderer.gau_ori_xyz_all_cu.copy_(renderer.gaussians.xyz)
                renderer.gau_ori_rot_all_cu.copy_(renderer.gaussians.rot)
                linked = apply_pose_driven_gaussian_links(renderer, links)
                pose_order = [names.index(name) for name in linked]
            if "camera_position" in data:
                position, look_at, up = (data[key] for key in ("camera_position", "camera_look_at", "camera_up"))
                height, width = int(data["camera_height"]), int(data["camera_width"])
                fov = float(data["camera_fov"])
            else:
                c = cfg["rendering"]
                position, look_at, up = c["camera_position"], c["camera_lookat"], c["camera_up"]
                height, width, fov = c["height"], c["width"], c["fovy"]
            camera_pos = np.asarray([position], dtype=np.float32)
            camera_xmat = camera_matrix(position, look_at, up)[None]
            images = []
            # Correct per-env rendering first; no cross-environment state mixing.
            for positions, quaternions in zip(data["positions"], data["quaternions"]):
                renderer.update_gaussian_properties(positions[pose_order], quaternions[pose_order][:, [1,2,3,0]], scalar_first=False)
                rgb, _ = renderer.render_batch(camera_pos, camera_xmat, height, width, np.asarray([fov], dtype=np.float32))
                images.append(rgb[0].detach().cpu().numpy())
            np.save(directory/"rgb.npy", np.stack(images))
            data.close()
        print("DONE", flush=True)


if __name__ == "__main__":
    main()
