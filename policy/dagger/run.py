"""Entry points for Chairman DAgger, routed through main.py."""
from contextlib import ExitStack
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
import shutil

import torch
import yaml

from core import MountedCameraConfig
from utils.evaluation import discover_checkpoints, evaluate_checkpoint, write_evaluation
from utils.experiment import load_run_config, make_run_scenario, project_path, record_video, seed_all, stamp


def load_config(name, overrides=()):
    cfg = load_run_config(name, overrides)
    cfg.pop("policy", None)  # Teacher policy settings come from the checkpoint.
    student = cfg["student"]
    for key in ("gru_size", "camera_interval_steps"):
        if type(student[key]) is not int or student[key] < 1:
            raise ValueError(f"student.{key} must be a positive integer")
    for key in ("shared_hidden_dims", "head_hidden_dims"):
        if not student[key] or any(type(width) is not int or width < 1 for width in student[key]):
            raise ValueError(f"student.{key} must contain positive layer sizes")
    if type(student["gs"]["batch_size"]) is not int or student["gs"]["batch_size"] < 1:
        raise ValueError("student.gs.batch_size must be a positive integer")
    camera = student["camera"]
    if any(type(camera[key]) is not int or camera[key] < 1 for key in ("width", "height")):
        raise ValueError("Student camera resolution must contain positive integers")
    if not 0 < camera["fov"] < 180:
        raise ValueError("Student camera fov must lie in (0, 180)")
    if cfg["environment"]["backend"] != "cuda":
        raise ValueError("Chairman DAgger uses a CUDA camera and requires environment.backend=cuda")
    if "video" in cfg and type(cfg["video"].get("save_gs_fpv", True)) is not bool:
        raise ValueError("video.save_gs_fpv must be boolean")
    if cfg["mode"] == "train":
        training = cfg["training"]
        if cfg["teacher"].get("kind", "skrl_ippo") not in ("skrl_ippo", "chairman_share"):
            raise ValueError("teacher.kind must be skrl_ippo or chairman_share")
        for key in ("replay_steps", "sequence_length", "minibatch_sequences", "updates_per_iteration"):
            if type(training[key]) is not int or training[key] < 1:
                raise ValueError(f"training.{key} must be a positive integer")
        if type(training["burn_in"]) is not int or training["burn_in"] < 0:
            raise ValueError("training.burn_in must be a non-negative integer")
        if training["replay_steps"] < max(training["rollout_steps"],
                                          training["burn_in"] + training["sequence_length"]):
            raise ValueError("training.replay_steps must fit a rollout and a full sequence with burn-in")
        if not 0 <= training["beta_min"] <= training["beta"] <= 1 or not 0 < training["beta_decay"] <= 1:
            raise ValueError("DAgger beta requires 0 <= beta_min <= beta <= 1 and 0 < beta_decay <= 1")
        for key in ("learning_rate", "max_grad_norm"):
            if not isfinite(training[key]) or training[key] <= 0:
                raise ValueError(f"training.{key} must be finite and positive")
        if type(training["save_replay"]) is not bool:
            raise ValueError("training.save_replay must be boolean")
        if not cfg["teacher"]["checkpoint"]:
            raise ValueError("DAgger training requires teacher.checkpoint")
    return cfg


def _student_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("kind") != "chairman_dagger" or payload.get("schema") != 1:
        raise ValueError(f"Not a Chairman DAgger student checkpoint: {path}")
    return payload


def _observation_settings(student):
    result = {key: value for key, value in student.items() if key != "pretrained_weights"}
    result["gs"] = {key: value for key, value in student["gs"].items()
                    if key not in ("batch_size", "cuda_home", "compile_jobs")}
    return result


def _load_student(controller, payload):
    if (payload["signature"] != controller.signature or
            _observation_settings(payload["student_config"]) != _observation_settings(controller.settings)):
        raise ValueError("Student checkpoint architecture, sensors or action spaces differ from this run")
    controller.net.load_state_dict(payload["student"])
    controller.encoder.load_state_dict(payload["encoder"])
    controller.clear_memory()


def _evaluation_checkpoints(cfg):
    evaluation = cfg["evaluation"]
    requested = cfg.get("video", {}).get("checkpoint")
    if requested and Path(requested).expanduser().is_absolute():
        path = Path(requested).expanduser()
        directory = project_path(evaluation["model_directory"]) if evaluation["model_directory"] else path.parent
        return directory, [(0, path)]
    if evaluation["model_directory"]:
        directory = project_path(evaluation["model_directory"])
    else:
        root = project_path(cfg["output_directory"])
        candidates = [(path.stat().st_mtime_ns, path.parent) for run in root.glob("*") if run.is_dir()
                      for path in run.glob(evaluation["checkpoint_pattern"]) if path.is_file()]
        if not candidates:
            raise FileNotFoundError(f"No student runs with checkpoints under {root}")
        directory = max(candidates)[1]
    if requested:
        return directory, [(0, directory / requested)]
    checkpoints = discover_checkpoints(directory, evaluation["checkpoint_pattern"])
    return directory, checkpoints if cfg["mode"] == "eval" else checkpoints[-1:]


def _teacher_backend(kind):
    if kind == "chairman_share":
        from env.chairman_env_share import ChairmanEnvShare
        from policy.share.ppo import SharedPPO, checkpoint_metadata

        return ChairmanEnvShare, SharedPPO, checkpoint_metadata

    from env.chairman_env_sk import ChairmanEnvSK
    from policy.skrl.ippo import SkrlIPPO, checkpoint_metadata

    return ChairmanEnvSK, SkrlIPPO, checkpoint_metadata


def run(cfg):
    from bridge.cuda_renderer import CUDAPoseBridge, prepare_cuda_backend
    from configs.g1 import with_unitree_upper_body_pd
    from .dagger import ChairmanDAgger, StudentController
    from .student_net import FrozenResNet18, StudentNet

    seed_all(cfg["environment"]["seed"])
    mode = cfg["mode"]
    record_fpv = mode == "eval_video" and cfg["video"].get("save_gs_fpv", True)
    training = cfg.get("training", {})
    student = cfg["student"]
    pretrained = student["pretrained_weights"]
    saved = None
    if mode == "train":
        teacher_path = project_path(cfg["teacher"]["checkpoint"])
        env_class, expert_class, checkpoint_metadata = _teacher_backend(cfg["teacher"].get("kind", "skrl_ippo"))
        teacher = checkpoint_metadata(teacher_path)
        teacher_config = teacher["policy_config"]
        cfg = {**cfg, "task": teacher.get("task_name", "chairman")}
        if training["checkpoint"]:
            saved = _student_checkpoint(project_path(training["checkpoint"]))
            if saved["teacher_policy_config"] != teacher_config or saved.get("task_name", "chairman") != cfg["task"]:
                raise ValueError("The teacher policies differ from the DAgger checkpoint")
    else:
        directory, checkpoints = _evaluation_checkpoints(cfg)
        saved = _student_checkpoint(checkpoints[0][1])
        teacher_config = saved["teacher_policy_config"]
        cfg = {**cfg, "task": saved.get("task_name", "chairman")}
        env_class, _, _ = _teacher_backend(teacher_config.get("name", "skrl_ippo"))
        # Evaluation follows the trained sensor/architecture settings. GPU resource limits
        # can be changed on the evaluation machine without changing those observations.
        student = {**saved["student_config"], "gs": {**saved["student_config"]["gs"],
                                                     **{key: student["gs"][key] for key in
                                                        ("batch_size", "cuda_home", "compile_jobs")}}}
        if mode == "eval_video" and shutil.which("ffmpeg") is None:
            raise FileNotFoundError("Student video export requires ffmpeg")

    if mode == "eval_video":
        camera_name = student["camera"]["name"]
        if record_fpv and (student["camera"]["width"] % 2 or student["camera"]["height"] % 2):
            raise ValueError("Student camera resolution must be even to save GS FPV video")
        preview_camera = {key: value for key, value in student["camera"].items() if key != "name"}
        cameras = {**cfg["environment"]["cameras"], camera_name: {"enabled": False, **preview_camera}}
        scenario = make_run_scenario({**cfg, "environment": {**cfg["environment"], "cameras": cameras}})
    else:
        scenario = make_run_scenario(cfg)
    control = teacher_config.get("control", {})
    if control.get("pd_profile") == "unitree_rl_lab":
        scenario = replace(scenario, robot=with_unitree_upper_body_pd(scenario.robot))
    print("Preparing gsplat CUDA extension (first run may compile it)...", flush=True)
    prepare_cuda_backend(scenario, student["gs"])
    augmentation = cfg.get("augmentation", {})
    with ExitStack() as stack:
        adapter = stack.enter_context(env_class(
            scenario, teacher_config, decimation=cfg["environment"]["decimation"],
            motion_checkpoint=project_path(cfg["environment"]["motion_checkpoint"]),
            action_rate_limits=control.get("action_rate_limits"),
            action_noise=augmentation.get("actions"),
            auto_reset=mode != "eval_video" or not cfg["video"]["stop_on_done"],
        ))
        env = adapter.core
        camera = MountedCameraConfig(**student["camera"])
        renderer = CUDAPoseBridge(scenario, camera, env.state, settings=student["gs"], dtype=torch.uint8)
        encoder = FrozenResNet18(pretrained=saved is None,
                                 weights_path=project_path(pretrained) if pretrained else None).to(env.device)
        net = StudentNet(student).to(env.device)
        controller = StudentController(env, net, encoder, renderer, student, capture_rgb=record_fpv,
                                       augmentation=augmentation)
        if saved is not None:
            _load_student(controller, saved)

        if mode == "train":
            expert = expert_class(adapter, teacher_config, rollout_steps=teacher["rollout_steps"], training=False)
            expert.load(teacher_path, restore_rng=False)
            for actor in expert.models.values():
                actor.eval()
                actor.requires_grad_(False)
            output = project_path(cfg["output_directory"]) / f"{training['model_name']}_{stamp()}"
            output.mkdir(parents=True, exist_ok=False)
            (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            trainer = ChairmanDAgger(controller, expert, cfg, output, teacher_config)
            if saved is not None:
                trainer.resume(saved)
            writer = None
            if training.get("tensorboard", True):
                from torch.utils.tensorboard import SummaryWriter
                writer = stack.enter_context(SummaryWriter(str(output / "tensorboard")))
            print(f"DAgger training output: {output}", flush=True)
            result = trainer.train(writer)
            print(f"Student checkpoint: {result}", flush=True)
            return result

        net.eval()
        if mode == "eval":
            settings = cfg["evaluation"]
            output = (project_path(settings["output_directory"]) if settings["output_directory"]
                      else directory / f"evaluation_{stamp()}")
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.yaml").write_text(yaml.safe_dump({**cfg, "student": student}, sort_keys=False))
            summaries, episodes = [], []
            for index, (_, path) in enumerate(checkpoints):
                if index:
                    saved = _student_checkpoint(path)
                    if (saved["teacher_policy_config"] != teacher_config
                            or saved.get("task_name", "chairman") != cfg["task"]):
                        raise ValueError("Checkpoints in one evaluation must share the same task configuration")
                    _load_student(controller, saved)
                seed_all(settings["seed"])
                summary, rows = evaluate_checkpoint(env, controller, settings, path.name, saved["env_steps"])
                summaries.append(summary)
                episodes.extend(rows)
                print(json.dumps(summary), flush=True)
            write_evaluation(output, summaries, episodes, scenario.num_stages, "chairman_dagger",
                             algorithm="DAgger", prefix="eval_dagger")
            print(f"DAgger evaluation output: {output}", flush=True)
            return output

        settings = cfg["video"]
        checkpoint = checkpoints[0][1]
        name = f"{checkpoint.stem}_{settings['view']}_{stamp()}"
        output = project_path(settings["output"]) if settings["output"] else directory / "videos" / f"{name}.mp4"
        fpv_output = output.with_name(f"{output.stem}_gs_fpv.mp4") if record_fpv else None
        diagnostic = checkpoint.parent / "diagnostic" / name if settings.get("diagnostic_graphs", False) else None
        record_video(env, controller, settings, output, diagnostic_directory=diagnostic, student_video_output=fpv_output)
        print(f"Genesis video: {output}", flush=True)
        if fpv_output is not None:
            print(f"GS student FPV: {fpv_output}", flush=True)
        return output
