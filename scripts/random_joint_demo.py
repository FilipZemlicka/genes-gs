"""G1 + chair: random joint targets, measured states and a recorded camera.

Run from genes-gs_v2:
    python scripts/random_joint_demo.py
    python scripts/random_joint_demo.py --seconds 5 --output outputs/my_demo.mp4
    python scripts/random_joint_demo.py --no-headless

The robot's base is free by default. Use --no-free-base for isolated joint tests.
Random joint targets do not provide balance or walking control.
"""
from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core import AssetConfig, CameraConfig, Pose, RobotConfig, Scenario
from data.robot.g1.spec import G1_JOINT_NAMES, LEG_DEFAULTS, actuator_parameters, read_joint_limits
from utils.modules import integration
from utils.video import FFmpegVideoWriter


def make_scenario(args) -> Scenario:
    kp, kd, effort = actuator_parameters(torch.device("cpu"))
    return Scenario(
        robot=RobotConfig(
            name="g1", file="data/robot/g1/urdf/g1_mygym.urdf",
            pose=Pose(position=(0.0, 0.0, 0.8)), fixed=not args.free_base,
            joint_names=G1_JOINT_NAMES,
            initial_joint_positions=LEG_DEFAULTS + (0.0,) * 31,
            kp=tuple(kp.tolist()), kd=tuple(kd.tolist()), force_limit=tuple(effort.tolist()),
        ),
        assets=(AssetConfig(
            name="chair", file="data/assets/chair/urdf/chair.urdf",
            pose=Pose(position=(0.9, 0.0, 0.03)), fixed=True,
        ),),
        cameras=(CameraConfig(
            name="overview", position=(2.6, -3.0, 1.9), look_at=(0.45, 0.0, 0.8),
            width=args.width, height=args.height, fov=50.0,
        ),),
        num_envs=2, env_spacing=(3.0, 3.0), dt=0.005,
        backend=args.backend, seed=args.seed, headless=args.headless,
        real_time=not args.headless,
    )


@torch.no_grad()
def run(args) -> Path:
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("Video export requires ffmpeg on PATH")
    output = args.output.expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    scenario = make_scenario(args)
    lower, upper = read_joint_limits(scenario.resolve_path(scenario.robot.file))
    Genesis = integration("genesis/genesis.py").Genesis

    with Genesis(scenario) as sim:
        # Reset can use a modified SceneState returned by get_state().
        scene = sim.get_state()
        scene.robot.position[:] = torch.tensor([0.0, 0.0, 0.8], device=sim.device)
        scene.assets["chair"].position[:] = torch.tensor([0.9, 0.0, 0.03], device=sim.device)
        initial = sim.reset(scene)
        camera = initial.cameras["overview"]
        generator = torch.Generator(device=sim.device).manual_seed(args.seed)
        center = initial.robot.joints.position
        low = torch.maximum(center - args.amplitude, torch.tensor(lower, device=sim.device))
        high = torch.minimum(center + args.amplitude, torch.tensor(upper, device=sim.device))
        if (low > high).any():
            raise ValueError("Initial joint pose lies outside the configured sampling range")
        targets = center.clone()
        target_interval = max(1, round(args.target_seconds / scenario.dt))
        frames = max(1, round(args.seconds * args.fps))
        times, positions, velocities, requested = [], [], [], []
        camera_positions, camera_quaternions = [], []

        with FFmpegVideoWriter(output, width=camera.width, height=camera.height, fps=args.fps) as writer:
            for frame in range(frames):
                # Alternate 6/7 substeps at 30 FPS: video time matches simulation time.
                desired_step = round((frame + 1) / (args.fps * scenario.dt))
                while sim.step_count < desired_step:
                    if sim.step_count % target_interval == 0:
                        random = torch.rand(center.shape, device=sim.device, generator=generator)
                        targets = low + random * (high - low)
                    sim.set_targets(targets)
                    sim.step()

                state = sim.get_state(render_cameras=True)
                camera = state.cameras["overview"]
                writer.add(camera.rgb.numpy())

                # Read measured joint positions and velocities, not just requested targets.
                times.append(state.simulation_time)
                positions.append(state.robot.joints.position[0].cpu().numpy())
                velocities.append(state.robot.joints.velocity[0].cpu().numpy())
                requested.append(targets[0].cpu().numpy().copy())
                camera_positions.append(camera.position.cpu().numpy())
                camera_quaternions.append(camera.quaternion.cpu().numpy())
                if frame % args.fps == 0:
                    error = (targets - state.robot.joints.position).abs().mean().item()
                    print(f"t={state.simulation_time:.2f}s | "
                          f"{state.robot.joints.names[0]}: target={targets[0, 0].item():.3f}, "
                          f"measured={state.robot.joints.position[0, 0].item():.3f} rad | "
                          f"mean error={error:.3f} rad", flush=True)

        telemetry = output.with_suffix(".npz")
        np.savez_compressed(
            telemetry, time=np.asarray(times), joint_names=np.asarray(initial.robot.joints.names),
            joint_targets=np.stack(requested), joint_positions=np.stack(positions),
            joint_velocities=np.stack(velocities), camera_position=np.stack(camera_positions),
            camera_quaternion_wxyz=np.stack(camera_quaternions), fps=np.int32(args.fps),
        )
    print(f"Video: {output}\nJoint and camera states: {telemetry}", flush=True)
    return output


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True,
                        help="--no-headless opens a live viewer paced to simulation time")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--amplitude", type=float, default=0.2, help="Random deviation from initial pose, radians")
    parser.add_argument("--target-seconds", type=float, default=0.5, help="Interval between new random targets")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--free-base", action=argparse.BooleanOptionalAction, default=True,
                        help="Let the robot base move/fall; --no-free-base fixes the base")
    parser.add_argument("--output", type=Path, default=Path("outputs/random_joint_demo.mp4"))
    args = parser.parse_args()
    for name in ("seconds", "amplitude", "target_seconds"):
        if not isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not 1 <= args.fps <= 200:
        parser.error("--fps must lie between 1 and 200")
    if min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        parser.error("Video width and height must be positive even numbers")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must use the .mp4 extension")
    return args


if __name__ == "__main__":
    run(parse_args())
