"""Chairman: train six PPO policies, evaluate checkpoints, or record video.

    python main.py chairman/train_ppo
    python main.py chairman/eval_ppo
    python main.py chairman/eval_ppo_video
    python main.py chairman_dagger/train
    python main.py chairman_dagger/eval
    python main.py chairman_dagger/video

    python main.py --no-headless
    python main.py --headless --num-envs 4 --seconds 5
    python main.py --headless --video outputs/chairman_env_demo.mp4
    python main.py --headless --policy-config chairman/policies/ppo

Without a run config, the original random-action/inference demo is used.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
import shutil

import torch

from core import CameraConfig, MountedCameraConfig, Scenario
from configs.scene import asset_config, robot_config, room_config
from env.chairman_env import ChairmanEnv
from utils.config import read_yaml_config
from utils.video import FFmpegVideoWriter
from utils.walk import DEFAULT_CHECKPOINT
from task.chairman.checker import DEFAULT_STAGE_TIME_LIMITS


ROOT = Path(__file__).resolve().parent


def make_scenario(args) -> Scenario:
    assets = getattr(args, "assets", None)
    cameras = getattr(args, "cameras", None)
    if assets is None or cameras is None:
        defaults = read_yaml_config("chairman/base")["environment"]
        if assets is None:
            assets = defaults["assets"]
        if cameras is None:
            cameras = defaults["cameras"]
    robot = deepcopy(robot_config(getattr(args, "robot", "g1")))
    robot_position = getattr(args, "robot_position", None)
    if robot_position is not None:
        robot = replace(robot, pose=replace(robot.pose, position=tuple(robot_position)))
    robot_urdf = getattr(args, "robot_urdf", None)
    if robot_urdf is not None:
        robot = replace(robot, file=robot_urdf, urdf_file=robot_urdf)
    camera_configs = []
    for name, config in cameras.items():
        options = dict(config)
        if options.pop("enabled", True):
            for key in ("position", "look_at", "up"):
                if key in options:
                    options[key] = tuple(options[key])
            camera_type = MountedCameraConfig if "link" in options else CameraConfig
            camera_configs.append(camera_type(name=name, **options))
    return Scenario(
        robot=replace(robot, fixed=not args.free_base),
        assets=tuple(asset_config(name, spec) for name, spec in assets.items()),
        room=room_config(getattr(args, "room", None)),
        cameras=tuple(camera_configs),
        num_envs=args.num_envs, env_spacing=tuple(getattr(args,"env_spacing",(3.,3.))), dt=getattr(args,"dt",.005),
        backend=args.backend, seed=args.seed,
        headless=args.headless, real_time=not args.headless,
        task_name=getattr(args, "task_name", "chairman"),
        stage_time_limits=tuple(getattr(args,"stage_time_limits",DEFAULT_STAGE_TIME_LIMITS)),
        snapshot_probability=getattr(args,"snapshot_probability",.1),
        snapshot_capacity_per_stage=getattr(args,"snapshot_capacity",1024),
        reset_curriculum_enabled=getattr(args,"reset_curriculum",True),
        stage0_reset_probability=getattr(args,"stage0_reset_probability",.2),
        enable_disk_load=getattr(args,"enable_disk_load",False),
        enable_disk_save=getattr(args,"enable_disk_save",False),
        disk_save_probability=getattr(args,"disk_save_probability",.01),
        snapshot_directory=getattr(args,"snapshot_directory","outputs/snapshots/chairman"),
    )


@torch.no_grad()
def run(args):
    if args.video and shutil.which("ffmpeg") is None:
        raise FileNotFoundError("Video export requires ffmpeg on PATH")
    if args.video:
        from utils.video import select_video_camera
        args.cameras = select_video_camera(read_yaml_config("chairman/base")["environment"]["cameras"],
                                           "overview", width=args.width, height=args.height)
    scenario = make_scenario(args)
    policy_config = None
    env_options = {}
    if args.policy_config:
        from policy.ppo.multi_ppo import MultiPPO, load_policy_config, observation_fields
        policy_config = load_policy_config(args.policy_config)
        env_options["observation_fields"] = observation_fields(policy_config)
        env_options["reward_config"] = policy_config
    checkpoint = args.motion_checkpoint.expanduser()
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    with ExitStack() as stack:
        env = stack.enter_context(ChairmanEnv(scenario, motion_checkpoint=checkpoint, **env_options))
        policy = MultiPPO(env, policy_config) if policy_config is not None else None
        if args.policy_checkpoint:
            policy.load(args.policy_checkpoint, training=False)
        if policy is not None:
            print("Six PPO policies: inference only; " + ("checkpoint loaded" if args.policy_checkpoint else "untrained weights"), flush=True)
        obs, _ = env.reset()
        print(f"Observation: {tuple(obs.shape)}; per-world space: {env.observation_space.shape}")
        print(f"Action: {env.action_space.shape} = 31 upper-body angles + vx, vy, yaw_rate", flush=True)

        generator = torch.Generator(device=env.device).manual_seed(args.seed)
        actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        center = torch.tensor(scenario.robot.initial_joint_positions[12:], device=env.device)
        target_interval = max(1, round(args.target_seconds/env.control_dt))
        steps = max(1, ceil(args.seconds/env.control_dt))
        writer, video = None, None
        if args.video:
            video = args.video.expanduser()
            if not video.is_absolute():
                video = ROOT / video
            camera = env.state.cameras["overview"]
            writer = stack.enter_context(FFmpegVideoWriter(
                video, width=camera.width, height=camera.height, fps=args.fps))
        frame_interval = round(1/(args.fps*env.control_dt))
        for step in range(steps):
            if policy is not None:
                actions, _ = policy.act(obs, deterministic=True)
            elif step % target_interval == 0:
                # Placeholder for: actions = neural_network(obs).
                random = torch.rand(actions.shape, device=env.device, generator=generator)*2-1
                actions[:, :31] = center + args.amplitude*random[:, :31]
                actions[:, 31:] = random[:, 31:]*torch.tensor([0.15, 0.05, 0.15], device=env.device)

            obs, _ = env.step(actions)
            if writer is not None and step % frame_interval == 0:
                camera = env.get_state(render_cameras=True).cameras["overview"]
                writer.add(camera.rgb.numpy())
            if step % 50 == 0:
                print(f"t={env.state.simulation_time:.2f}s | obs={tuple(obs.shape)} | "
                      f"command={env.previous_action[0, 31:].cpu().tolist()} | "
                      f"stage={env.state.stage[0].item()} | stage time={env.state.stage_elapsed[0].item():.2f}s | "
                      f"base height={env.state.robot.position[0, 2].item():.3f}m", flush=True)
        if video:
            print(f"Video: {video.resolve()}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", help="Run config, e.g. chairman_share/train or chairman_dagger/train")
    parser.add_argument("overrides", nargs="*", help="YAML overrides: environment.num_envs=2 training.iterations=1")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=None,
                        help="Override environment.headless, also when using a YAML run config")
    parser.add_argument("--free-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=8.)
    parser.add_argument("--amplitude", type=float, default=0.1, help="Upper-body random angle deviation, radians")
    parser.add_argument("--target-seconds", type=float, default=0.5)
    parser.add_argument("--motion-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--policy-config", type=Path, default=None,
                        help="Standalone multi-PPO config, e.g. chairman/policies/ppo; inference only")
    parser.add_argument("--policy-checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--stage-time-limits", type=float, nargs="+", default=DEFAULT_STAGE_TIME_LIMITS,
                        help="Seconds allowed per stage; list length determines stage count")
    parser.add_argument("--reset-curriculum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--snapshot-probability", type=float, default=.1)
    parser.add_argument("--snapshot-capacity", type=int, default=1024, help="Maximum snapshots per stage")
    parser.add_argument("--stage0-reset-probability", type=float, default=.2)
    parser.add_argument("--enable-disk-load", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-disk-save", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--disk-save-probability", type=float, default=.01,
                        help="Disk save probability per snapshot recorded in RAM")
    parser.add_argument("--snapshot-directory", type=Path, default=Path("outputs/snapshots/chairman"))
    parser.add_argument("--video", type=Path, default=None, help="Optional MP4 from environment 0")
    parser.add_argument("--fps", type=int, choices=(1, 2, 5, 10, 25, 50), default=25)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.config is None and args.headless is None:
        args.headless = True
    if args.policy_checkpoint and not args.policy_config:
        parser.error("--policy-checkpoint requires --policy-config")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    for field in ("seconds", "amplitude", "target_seconds"):
        if not isfinite(getattr(args, field)) or getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be finite and positive")
    if min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        parser.error("Video width and height must be positive even numbers")
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video must use the .mp4 extension")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.config:
        family = args.config.split("/", 1)[0]
        if family == "chairman_dagger":
            from policy.dagger.run import load_config as load_run_config, run as run_experiment
        elif family == "chairman_share":
            from policy.share.run import load_config as load_run_config, run as run_experiment
        else:
            from utils.experiment import load_run_config, run_experiment
        overrides = list(args.overrides)
        if args.headless is not None:
            overrides.append(f"environment.headless={'true' if args.headless else 'false'}")
        config = load_run_config(args.config, overrides)
        if args.print_config:
            import yaml
            print(yaml.safe_dump(config, sort_keys=False))
        else:
            if family == "chairman_share":
                run_experiment(config, config_name=args.config, overrides=overrides)
            else:
                run_experiment(config)
    else:
        run(args)
