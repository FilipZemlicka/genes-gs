"""Train, evaluate checkpoints and record video for six skrl IPPO policies."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import shutil

import yaml

from policy.layout import ACTION_GROUPS
from utils.experiment import (load_run_config, make_run_scenario, project_path,
                              record_video, seed_all, stamp)
from utils.evaluation import discover_checkpoints, evaluate_checkpoint, write_evaluation
from utils.tensorboard import TrainingTensorBoard
from utils.training_console import TrainingConsole


def load_config(name='chairman_skrl/train', overrides=()):
    cfg = load_run_config(name, overrides)
    if type(cfg.get('debug', False)) is not bool:
        raise ValueError('debug must be boolean')
    policy = cfg.get('policy', {})
    if policy.get('name') != 'skrl_ippo' or set(policy.get('policies', {})) != set(ACTION_GROUPS):
        raise ValueError('Configuration must contain policy.name: skrl_ippo and six Chairman policies')
    if cfg['training']['rollout_steps'] < 2:
        raise ValueError('training.rollout_steps must be >= 2')
    if policy.get('ippo', {}).get('time_limit_bootstrap') is not True:
        raise ValueError('policy.ippo.time_limit_bootstrap must be true')
    return cfg


def run(cfg, *, env_factory=None):
    # Keep --print-config independent of skrl and Genesis installation/import.
    from env.chairman_env_sk import ChairmanEnvSK
    from policy.skrl.ippo import SkrlIPPO, checkpoint_metadata

    seed_all(cfg['environment']['seed'])
    mode = cfg['mode']
    debug = cfg.get('debug', False)
    policy_config = deepcopy(cfg['policy'])
    rollout_steps = cfg['training']['rollout_steps']
    checkpoint = None
    if debug:
        directory = project_path(cfg['output_directory'])
        checkpoints = [(0, None)]
        if mode == 'eval_video' and shutil.which('ffmpeg') is None:
            raise FileNotFoundError('Video recording requires ffmpeg')
    elif mode == 'train':
        if cfg['training']['checkpoint']:
            checkpoint = project_path(cfg['training']['checkpoint'])
            metadata = checkpoint_metadata(checkpoint)
            if metadata['policy_config'] != policy_config or metadata['rollout_steps'] != rollout_steps:
                raise ValueError('Resume configuration must match the saved policy and rollout_steps')
    else:
        directory = project_path(cfg['evaluation']['model_directory'])
        if mode == 'eval':
            checkpoints = discover_checkpoints(directory, cfg['evaluation']['checkpoint_pattern'])
            metadata = checkpoint_metadata(checkpoints[0][1])
        else:
            if shutil.which('ffmpeg') is None:
                raise FileNotFoundError('Video recording requires ffmpeg')
            checkpoint = Path(cfg['video']['checkpoint']).expanduser()
            checkpoint = checkpoint if checkpoint.is_absolute() else directory / checkpoint
            metadata = checkpoint_metadata(checkpoint)
        # Use the trained architecture, input selections, algorithm and rewards.
        policy_config = metadata['policy_config']
        rollout_steps = metadata['rollout_steps']
    scenario = make_run_scenario(cfg)
    options = dict(policy_config=policy_config, decimation=cfg['environment']['decimation'],
                   motion_checkpoint=project_path(cfg['environment']['motion_checkpoint']))
    if debug:
        options.update(debug=True, debug_command=cfg['debug_actions']['command'],
                       debug_joint_positions=cfg['debug_actions']['joint_positions'])
    if mode == 'eval_video':
        options['auto_reset'] = not cfg['video']['stop_on_done']
    with (env_factory or ChairmanEnvSK)(scenario, **options) as env, ExitStack() as stack:
        policy = SkrlIPPO(env, policy_config, rollout_steps=rollout_steps, training=mode == 'train')
        if mode == 'train':
            label = f"{cfg['training']['model_name']}{'_debug' if debug else ''}"
            output = project_path(cfg['output_directory']) / f'{label}_{stamp()}'
            output.mkdir(parents=True, exist_ok=False)
            (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
            (output / 'policy_config.yaml').write_text(yaml.safe_dump(policy_config, sort_keys=False))
            if checkpoint is not None:
                policy.load(checkpoint, training=True)
            # Resume continues weights/optimizers/counters from a fresh environment reset.
            env.reset()
            def save():
                path = output / f'checkpoint_{policy.env_steps:012d}.pt'
                policy.save(path)
                return path
            last_checkpoint = None if debug else save()
            monitor = (stack.enter_context(TrainingTensorBoard(output / 'tensorboard', env.core))
                       if cfg['training'].get('tensorboard', True) else None)
            print(f"{'Debug' if debug else 'Training'} output: {output}", flush=True)
            console = TrainingConsole(cfg['training']['iterations'], policy.env_steps)
            for iteration in range(1, console.iterations + 1):
                diagnostics = {} if monitor else None
                if monitor:
                    monitor.begin_iteration()
                metrics = policy.train_iteration(on_step=monitor.observe_step if monitor else None,
                                                 diagnostics=diagnostics)
                telemetry = monitor.write(policy.updates, policy.env_steps, metrics, diagnostics) if monitor else None
                row = dict(update=policy.updates, env_steps=policy.env_steps, policies=metrics)
                with (output / 'metrics.jsonl').open('a') as handle:
                    handle.write(json.dumps(row) + '\n')
                if not debug and policy.updates % cfg['training']['save_interval'] == 0:
                    last_checkpoint = save()
                console.update(iteration, row, telemetry=telemetry, snapshots=env.core.curriculum.snapshot_counts,
                               checkpoint=last_checkpoint)
            if not debug:
                print(f'Checkpoint: {save()}', flush=True)
            return output
        if mode == 'eval':
            settings = cfg['evaluation']
            output = (project_path(settings['output_directory']) if settings['output_directory']
                      else directory / f'evaluation_{stamp()}')
            output.mkdir(parents=True, exist_ok=False)
            (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
            (output / 'policy_config.yaml').write_text(yaml.safe_dump(policy_config, sort_keys=False))
            summaries, episodes = [], []
            for filename_steps, path in checkpoints:
                seed_all(settings['seed'])
                if not debug:
                    policy.load(path)
                summary, rows = evaluate_checkpoint(
                    env.core, policy, settings, 'debug' if debug else path.name,
                    policy.env_steps or filename_steps)
                summaries.append(summary)
                episodes.extend(rows)
                print(json.dumps(summary), flush=True)
            write_evaluation(output, summaries, episodes, scenario.num_stages, 'chairman_skrl')
            print(f'Evaluation output: {output}', flush=True)
            return output
        if not debug:
            policy.load(checkpoint)
        settings = cfg['video']
        output = (project_path(settings['output']) if settings['output'] else directory / 'videos' /
                  f"{'debug' if debug else checkpoint.stem}_{settings['view']}_{stamp()}.mp4")
        record_video(env.core, policy, settings, output)
        print(f'Video: {output}', flush=True)
        return output
