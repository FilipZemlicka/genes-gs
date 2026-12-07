"""Config-driven training, checkpoint evaluation and a single-world video."""
from contextlib import ExitStack
from dataclasses import replace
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

from core import CameraConfig
from policy.ppo.multi_ppo import MultiPPO, load_policy_config, observation_fields
from utils.config import ROOT, read_yaml_config
from utils.evaluation import discover_checkpoints, evaluate_checkpoint, write_evaluation
from utils.tensorboard import TrainingTensorBoard
from utils.video import FFmpegVideoWriter, update_evaluation_camera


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
    if cfg.get("mode") not in ("train", "eval", "eval_video") or cfg.get("task") != "chairman":
        raise ValueError("Run configs require task: chairman and mode: train/eval/eval_video")
    for section, keys in (("environment", ("num_envs", "decimation")), ("training", ("iterations", "rollout_steps", "save_interval")),
                          ("evaluation", ("episodes", "total_step_cap")), ("video", ("width", "height", "fps"))):
        for key in keys:
            value = cfg[section][key]
            if type(value) is not int or value < 1:
                raise ValueError(f"{section}.{key} must be a positive integer")
    video = cfg["video"]
    if video["view"] not in ("robot", "third_person"):
        raise ValueError("video.view must be robot or third_person")
    if any(video[key] % 2 for key in ("width", "height")):
        raise ValueError("Video width/height must be even")
    if not isfinite(video["seconds"]) or video["seconds"] <= 0:
        raise ValueError("video.seconds must be finite and positive")
    dt = cfg["environment"]["dt"]
    if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not isfinite(dt) or dt<=0:
        raise ValueError("environment.dt must be finite and positive")
    control_dt = dt * cfg["environment"]["decimation"]
    if all(abs(control_dt-period)>1e-8 for period in (.02,.05)):
        raise ValueError("environment.dt * decimation must be 0.02 s (50 Hz) or 0.05 s (20 Hz)")
    for section, keys in (("evaluation", ("count_timeouts_as_failures",)), ("video", ("stop_on_done",))):
        for key in keys:
            if type(cfg[section][key]) is not bool:
                raise ValueError(f"{section}.{key} must be boolean")
    if type(cfg["training"].get("tensorboard", True)) is not bool:
        raise ValueError("training.tensorboard must be boolean")
    # Video always uses one world, even if the user inherited a larger training batch.
    if cfg["mode"] == "eval_video":
        cfg["environment"]["num_envs"] = 1
    if cfg["mode"] != "train":
        cfg["environment"].update(reset_curriculum=False,enable_disk_load=False,enable_disk_save=False)
    return cfg


def make_run_scenario(cfg):
    from main import make_scenario
    args = dict(cfg["environment"])
    video = cfg["video"]
    args.update(video=cfg["mode"]=="eval_video", width=video["width"],height=video["height"])
    scenario = make_scenario(SimpleNamespace(**args))
    if cfg["mode"] == "eval_video":
        camera = video["third_person"]
        scenario = replace(scenario,cameras=(CameraConfig(name="evaluation",width=video["width"],height=video["height"],
                           position=tuple(camera["position"]),look_at=tuple(camera["look_at"]),fov=video["fov"]),))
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
            save()
            monitor = (stack.enter_context(TrainingTensorBoard(output / "tensorboard", env))
                       if cfg["training"].get("tensorboard", True) else None)
            print(f"Training output: {output}",flush=True)
            for _ in range(cfg["training"]["iterations"]):
                diagnostics = {} if monitor else None
                if monitor:
                    monitor.begin_iteration()
                rollout = policy.collect(env, rollout_steps=cfg["training"]["rollout_steps"],
                                         on_step=monitor.observe_step if monitor else None)
                metrics = policy.update(rollout, diagnostics=diagnostics)
                if monitor:
                    monitor.write(policy.updates, policy.env_steps, metrics, diagnostics)
                record = dict(update=policy.updates,env_steps=policy.env_steps,policies=metrics)
                with (output/"metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record)+"\n")
                print(json.dumps(record),flush=True)
                if policy.updates % cfg["training"]["save_interval"] == 0:
                    save()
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
def record_video(env, policy, settings, output):
    obs, _ = env.reset(stage0_only=True)
    steps = max(1,ceil(settings["seconds"]/env.control_dt))
    # Schedule frames by simulation time. At 20 Hz, e.g. 25 FPS cannot be
    # represented by an integer number of control steps between frames.
    total_frames = max(1,ceil(settings["seconds"]*settings["fps"]))
    frame_index = 1  # the first frame is recorded at t=0
    with FFmpegVideoWriter(output,width=settings["width"],height=settings["height"],fps=settings["fps"]) as writer:
        def frame():
            update_evaluation_camera(env,settings)
            state = env.sim.get_camera_state("evaluation",render=True)
            return state.rgb.numpy()
        writer.add(frame())
        for step in range(steps):
            actions, _ = policy.act(obs,deterministic=True)
            obs, _ = env.step(actions)
            done = bool(env.last_step_info["done"][0])
            elapsed = (step+1)*env.control_dt
            end_frame = min(total_frames, int((elapsed+1e-9)*settings["fps"])+1)
            if end_frame > frame_index:
                rgb = frame()
                for _ in range(end_frame-frame_index):
                    writer.add(rgb)
                frame_index = end_frame
            elif done and settings["stop_on_done"]:
                writer.add(frame())
            if done and settings["stop_on_done"]:
                print(f"Recording stopped at {(step+1)*env.control_dt:.2f} s of "
                      f"{settings['seconds']:g} s: episode ended and video.stop_on_done=true. "
                      "Set video.stop_on_done=false to continue recording across episode resets.",flush=True)
                break
