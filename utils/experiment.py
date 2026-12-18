"""Config-driven training, checkpoint evaluation and a single-world video."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from math import ceil, isfinite
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from policy.ppo.multi_ppo import MultiPPO, load_policy_config, observation_fields
from utils.config import ROOT, read_yaml_config
from utils.evaluation import discover_checkpoints, evaluate_checkpoint, write_evaluation
from utils.tensorboard import TrainingTensorBoard
from utils.training_console import TrainingConsole
from utils.video import FFmpegVideoWriter, select_video_camera, update_evaluation_camera
from utils.video_table import JointPositionWindow
from utils.video_diagnostics import VideoRewardDiagnostics


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT/path


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_utc")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_run_config(name, overrides=()):
    cfg = read_yaml_config(name, overrides)
    mode = cfg.get("mode")
    mode_sections = {"train": ("training",), "eval": ("evaluation",), "eval_video": ("evaluation", "video")}
    if mode not in mode_sections or cfg.get("task") not in ("chairman", "chairman_new"):
        raise ValueError("Run configs require a Chairman task and mode: train/eval/eval_video")
    for section in ("environment", *mode_sections[mode]):
        if section not in cfg:
            raise ValueError(f"{mode} requires a {section} section")
    for section, keys in (("environment", ("num_envs", "decimation")), ("training", ("iterations", "rollout_steps", "save_interval")),
                          ("evaluation", ("episodes", "total_step_cap")), ("video", ("fps",))):
        if section not in cfg:
            continue
        for key in keys:
            value = cfg[section][key]
            if type(value) is not int or value < 1:
                raise ValueError(f"{section}.{key} must be a positive integer")
    if "video" in cfg:
        video = cfg["video"]
        if video["view"] not in ("robot", "third_person"):
            raise ValueError("video.view must be robot or third_person")
        if type(video.get("table", False)) is not bool:
            raise ValueError("video.table must be boolean")
        if type(video.get("diagnostic_graphs", False)) is not bool:
            raise ValueError("video.diagnostic_graphs must be boolean")
        if type(video.get("render_GS", False)) is not bool:
            raise ValueError("video.render_GS must be boolean")
        if video.get("gs", {}).get("backend", "worker") not in ("cuda", "worker"):
            raise ValueError("video.gs.backend must be cuda or worker")
        if any(value is not None and (type(value) is not int or value < 2 or value % 2)
               for value in (video.get("width"), video.get("height"))):
            raise ValueError("Video width/height overrides must be positive even integers")
        if not isfinite(video["seconds"]) or video["seconds"] <= 0:
            raise ValueError("video.seconds must be finite and positive")
        if type(video["stop_on_done"]) is not bool:
            raise ValueError("video.stop_on_done must be boolean")
    dt = cfg["environment"]["dt"]
    if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not isfinite(dt) or dt<=0:
        raise ValueError("environment.dt must be finite and positive")
    control_dt = dt * cfg["environment"]["decimation"]
    if all(abs(control_dt-period)>1e-8 for period in (.02,.05)):
        raise ValueError("environment.dt * decimation must be 0.02 s (50 Hz) or 0.05 s (20 Hz)")
    if "evaluation" in cfg and type(cfg["evaluation"]["count_timeouts_as_failures"]) is not bool:
        raise ValueError("evaluation.count_timeouts_as_failures must be boolean")
    if type(cfg.get("training", {}).get("tensorboard", True)) is not bool:
        raise ValueError("training.tensorboard must be boolean")
    # Video always uses one world, even if the user inherited a larger training batch.
    if mode == "eval_video":
        cfg["environment"]["num_envs"] = 1
    if mode != "train":
        cfg["environment"].update(reset_curriculum=False,enable_disk_load=False,enable_disk_save=False)
    return cfg


def make_run_scenario(cfg):
    from main import make_scenario
    args = {**cfg["environment"], "task_name": cfg.get("task", "chairman")}
    if cfg["mode"] == "eval_video":
        video = cfg["video"]
        cameras = args.get("cameras")
        if cameras is None:
            cameras = read_yaml_config("chairman/base")["environment"]["cameras"]
        overrides = {**video.get("third_person", {}),
                     **{key: video[key] for key in ("width", "height", "fov") if video.get(key) is not None}}
        camera_name = video.get("camera", "evaluation")
        gs_name = video["gs"]["camera"] if video.get("render_GS", False) else None
        gs_overrides = video["gs"].get("camera_overrides", {}).get(gs_name, {}) if gs_name else {}
        if gs_name == camera_name:
            overrides = {**gs_overrides, **overrides}
        args["cameras"] = select_video_camera(cameras, camera_name, **overrides)
        if gs_name and gs_name != camera_name:
            args["cameras"].update(select_video_camera(cameras, gs_name, **gs_overrides))
    scenario = make_scenario(SimpleNamespace(**args))
    if cfg["mode"] == "eval_video":
        camera = next(camera for camera in scenario.cameras if camera.name == video.get("camera", "evaluation"))
        if camera.width % 2 or camera.height % 2:
            raise ValueError("Video camera width/height must be even")
    return scenario


def checkpoint_policy_config(path):
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state.get("kind") != "multi_ppo":
        raise ValueError(f"Not a six-policy MultiPPO checkpoint: {path}")
    return state["config"]


def run_experiment(cfg, *, env_factory=None):
    if cfg.get("checkpoint_format", "native") == "sb3_separate":
        return run_legacy_experiment(cfg,env_factory=env_factory)
    if cfg.get("checkpoint_format", "native") != "native":
        raise ValueError("checkpoint_format must be native or sb3_separate")
    if env_factory is None:
        from env.chairman_env import ChairmanEnv
        env_factory = ChairmanEnv
    seed_all(cfg["environment"]["seed"])
    mode = cfg["mode"]
    if mode == "train":
        policy_cfg = load_policy_config(cfg["policy_config"])
    else:
        directory = project_path(cfg["evaluation"]["model_directory"])
        if mode == "eval":
            checkpoints = discover_checkpoints(directory,cfg["evaluation"]["checkpoint_pattern"])
            policy_cfg = checkpoint_policy_config(checkpoints[0][1])
        else:
            if shutil.which("ffmpeg") is None:
                raise FileNotFoundError("Video export requires ffmpeg")
            checkpoint = Path(cfg["video"]["checkpoint"]).expanduser()
            checkpoint = checkpoint if checkpoint.is_absolute() else directory/checkpoint
            policy_cfg = checkpoint_policy_config(checkpoint)
    scenario = make_run_scenario(cfg)
    options = dict(observation_fields=observation_fields(policy_cfg),
                   reward_config=policy_cfg,
                   decimation=cfg["environment"]["decimation"],
                   motion_checkpoint=project_path(cfg["environment"]["motion_checkpoint"]))
    if mode == "eval_video":
        options["auto_reset"] = not cfg["video"]["stop_on_done"]
    with env_factory(scenario,**options) as env, ExitStack() as stack:
        policy = MultiPPO(env,policy_cfg)
        if mode == "train":
            output = project_path(cfg["output_directory"])/f"{cfg['training']['model_name']}_{stamp()}"
            output.mkdir(parents=True,exist_ok=False)
            (output/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
            (output/"policy_config.yaml").write_text(yaml.safe_dump(policy_cfg,sort_keys=False))
            if cfg["training"]["checkpoint"]:
                policy.load(project_path(cfg["training"]["checkpoint"]),training=True)
            env.reset()
            policy.train()
            def save():
                path = output/f"checkpoint_{policy.env_steps:012d}.pt"
                policy.save(path)
                return path
            last_checkpoint = save()
            monitor = (stack.enter_context(TrainingTensorBoard(output / "tensorboard", env))
                       if cfg["training"].get("tensorboard", True) else None)
            print(f"Training output: {output}",flush=True)
            console = TrainingConsole(cfg["training"]["iterations"], policy.env_steps)
            for iteration in range(1, console.iterations + 1):
                diagnostics = {} if monitor else None
                if monitor:
                    monitor.begin_iteration()
                rollout = policy.collect(env, rollout_steps=cfg["training"]["rollout_steps"],
                                         on_step=monitor.observe_step if monitor else None)
                metrics = policy.update(rollout, diagnostics=diagnostics)
                telemetry = monitor.write(policy.updates, policy.env_steps, metrics, diagnostics) if monitor else None
                record = dict(update=policy.updates,env_steps=policy.env_steps,policies=metrics)
                with (output/"metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record)+"\n")
                if policy.updates % cfg["training"]["save_interval"] == 0:
                    last_checkpoint = save()
                console.update(iteration, record, telemetry=telemetry, snapshots=env.curriculum.snapshot_counts,
                               checkpoint=last_checkpoint)
            print(f"Checkpoint: {save()}",flush=True)
            return output
        if mode == "eval":
            settings = cfg["evaluation"]
            output = project_path(settings["output_directory"]) if settings["output_directory"] else directory/f"evaluation_{stamp()}"
            output.mkdir(parents=True,exist_ok=False)
            (output/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
            summaries, episodes = [], []
            for filename_step,path in checkpoints:
                seed_all(settings["seed"])
                policy.load(path,training=False)
                x_step = policy.env_steps or filename_step
                summary, rows = evaluate_checkpoint(env,policy,settings,path.name,x_step)
                summaries.append(summary)
                episodes.extend(rows)
                print(json.dumps(summary),flush=True)
            write_evaluation(output,summaries,episodes,scenario.num_stages,cfg["task"])
            print(f"Evaluation output: {output}",flush=True)
            return output
        policy.load(checkpoint,training=False)
        video = cfg["video"]
        output = project_path(video["output"]) if video["output"] else directory/"videos"/f"{checkpoint.stem}_{video['view']}_{stamp()}.mp4"
        record_video(env,policy,video,output)
        print(f"Video: {output}",flush=True)
        return output


def run_legacy_experiment(cfg, *, env_factory=None):
    """Use the same evaluation/recording pipeline with the historical ABI."""
    from env.legacy_chairman_env import LegacyChairmanEnv
    from policy.ppo.legacy_sb3 import LegacySeparatePPO, discover_legacy_checkpoints
    if cfg["mode"] == "train":
        raise ValueError("sb3_separate supports eval and eval_video only")
    seed_all(cfg["environment"]["seed"])
    directory = project_path(cfg["evaluation"]["model_directory"])
    checkpoints = (discover_legacy_checkpoints(directory,cfg["evaluation"]["checkpoint_pattern"])
                   if cfg["mode"]=="eval" else [])
    if cfg["mode"]=="eval_video" and shutil.which("ffmpeg") is None:
        raise FileNotFoundError("Video export requires ffmpeg")
    scenario = make_run_scenario(cfg)
    options = dict(legacy_directory=directory,legacy_profile=cfg["legacy_profile"],
                   decimation=cfg["environment"]["decimation"],
                   motion_checkpoint=project_path(cfg["environment"]["motion_checkpoint"]))
    if cfg["mode"]=="eval_video":
        options["auto_reset"] = not cfg["video"]["stop_on_done"]
    with (env_factory or LegacyChairmanEnv)(scenario,**options) as env:
        print(f"Control: {1/env.control_dt:g} Hz; physics dt={scenario.dt:g} s; "
              f"decimation={env.decimation}",flush=True)
        policy = LegacySeparatePPO(env,directory,load_policy_config(cfg["policy_config"]))
        print("Legacy observations: "+str({name:spec["observation_dim"]
              for name,spec in policy.manifest["policies"].items()}),flush=True)
        if cfg["mode"]=="eval_video":
            checkpoint = Path(cfg["video"]["checkpoint"])
            policy.load(checkpoint)
            output = (project_path(cfg["video"]["output"]) if cfg["video"]["output"] else
                      ROOT/"outputs/chairman"/f"legacy_{checkpoint.stem}_{stamp()}.mp4")
            record_video(env,policy,cfg["video"],output)
            print(f"Video: {output}",flush=True)
            return output
        settings = cfg["evaluation"]
        output = project_path(settings["output_directory"] or "outputs/chairman/legacy_evaluation")/stamp()
        output.mkdir(parents=True,exist_ok=False)
        (output/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
        summaries,episodes = [],[]
        for filename_step,path in checkpoints:
            seed_all(settings["seed"])
            policy.load(path)
            summary,rows = evaluate_checkpoint(env,policy,settings,path.name,policy.env_steps or filename_step)
            summaries.append(summary)
            episodes.extend(rows)
            print(json.dumps(summary),flush=True)
        write_evaluation(output,summaries,episodes,scenario.num_stages,cfg["task"])
        print(f"Evaluation output: {output}",flush=True)
        return output


@torch.no_grad()
def record_video(env, policy, settings, output, *, diagnostic_directory=None, student_video_output=None):
    obs, _ = env.reset(stage0_only=True)
    diagnostics = VideoRewardDiagnostics(env.reward_manager) if diagnostic_directory is not None else None
    steps = max(1,ceil(settings["seconds"]/env.control_dt))
    # Schedule frames by simulation time. At 20 Hz, e.g. 25 FPS cannot be
    # represented by an integer number of control steps between frames.
    total_frames = max(1,ceil(settings["seconds"]*settings["fps"]))
    frame_index = 1  # the first frame is recorded at t=0
    stage_steps = [0] * env.scenario.num_stages
    elapsed = 0.
    table = None
    gs_preview = None
    def frame():
        update_evaluation_camera(env,settings)
        state = env.sim.get_camera_state(settings.get("camera", "evaluation"),render=True)
        if gs_preview is not None and gs_preview.is_open:
            scene = env.state
            gs_preview.update(gs_frame(scene), scene)
        return state.rgb.numpy()

    def update_table():
        if table is not None:
            table.update(env.state.robot.joints.position[0], env.last_joint_targets[0])

    with ExitStack() as stack:
        fpv_writer = None
        fpv_frame_index = 0
        last_student_rgb = downloaded_rgb = fpv_frame = None

        def write_student_frames():
            nonlocal fpv_writer, fpv_frame_index, downloaded_rgb, fpv_frame
            if fpv_frame_index == frame_index:
                return
            if last_student_rgb is None:
                raise RuntimeError("The student did not provide an FPV image for video recording")
            if last_student_rgb is not downloaded_rgb:
                fpv_frame = last_student_rgb.cpu().numpy()
                downloaded_rgb = last_student_rgb
            if fpv_writer is None:
                height, width = fpv_frame.shape[:2]
                fpv_writer = stack.enter_context(FFmpegVideoWriter(
                    student_video_output, width=width, height=height, fps=settings["fps"]))
            for _ in range(frame_index - fpv_frame_index):
                fpv_writer.add(fpv_frame)
            fpv_frame_index = frame_index

        if settings.get("render_GS", False):
            from utils.gs_preview import GSPreview

            gs_settings = settings["gs"]
            gs_camera = next(camera for camera in env.scenario.cameras if camera.name == gs_settings["camera"])
            gs_preview = stack.enter_context(GSPreview(gs_camera.name))
            if gs_preview.is_open:
                if gs_settings.get("backend", "worker") == "cuda":
                    from bridge.cuda_renderer import CUDAPoseBridge

                    gs_bridge = CUDAPoseBridge(env.scenario, gs_camera, env.state, settings=gs_settings, dtype=torch.uint8)
                    worlds = slice(gs_camera.env_index, gs_camera.env_index + 1)

                    def gs_frame(scene):
                        # The desktop preview is the RGB consumer that needs a host copy.
                        return gs_bridge.render(scene, worlds)[0].cpu()
                else:
                    from bridge.pose_bridge import PoseBridge

                    gs_bridge = PoseBridge.from_scenario(env.scenario, gs_settings)
                    stack.callback(gs_bridge.close)

                    def gs_frame(scene):
                        return gs_bridge.render_camera(scene, gs_camera)
        if settings.get("table", False):
            table = stack.enter_context(JointPositionWindow(
                env.action_names[:-3], env.state.robot.joints.names,
                env.action_space.low[:-3], env.action_space.high[:-3]))
        update_table()
        first_frame = frame()
        height, width = first_frame.shape[:2]
        writer = stack.enter_context(FFmpegVideoWriter(output,width=width,height=height,fps=settings["fps"]))
        writer.add(first_frame)
        for step in range(steps):
            stage_steps[int(env.state.stage[0])] += 1
            actions, action_info = policy.act(obs,deterministic=True)
            if student_video_output is not None:
                # The policy samples its RGB at the start of the control step,
                # after Genesis may already have queued a frame for this time.
                last_student_rgb = action_info.get("student_rgb")
                write_student_frames()
            obs, rewards = env.step(actions)
            update_table()
            done = bool(env.last_step_info["done"][0])
            elapsed = (step+1)*env.control_dt
            if diagnostics is not None:
                diagnostics.observe_step(env, rewards, elapsed, done)
            end_frame = min(total_frames, int((elapsed+1e-9)*settings["fps"])+1)
            if end_frame > frame_index:
                rgb = frame()
                for _ in range(end_frame-frame_index):
                    writer.add(rgb)
                frame_index = end_frame
            elif done and settings["stop_on_done"]:
                writer.add(frame())
                frame_index += 1
            if done and settings["stop_on_done"]:
                print(f"Recording stopped at {elapsed:.2f} s of "
                      f"{settings['seconds']:g} s: episode ended and video.stop_on_done=true. "
                      "Set video.stop_on_done=false to continue recording across episode resets.",flush=True)
                break
        if student_video_output is not None:
            # Use the last observed image for a final frame after the last action.
            write_student_frames()
    if diagnostics is not None:
        print(f"Reward diagnostics: {diagnostics.write(diagnostic_directory, elapsed)}", flush=True)
    print(f"Video timing: {elapsed:.2f} s simulated at {1/env.control_dt:g} Hz, "
          f"{frame_index/settings['fps']:.2f} s encoded "
          f"({frame_index} frames at {settings['fps']} FPS).", flush=True)
    print("Simulated time by stage: " + ", ".join(
        f"{stage}: {count*env.control_dt:.2f} s" for stage, count in enumerate(stage_steps)),
        flush=True)
