"""Train, evaluate checkpoints and record video for six skrl IPPO policies."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import shutil

import yaml

from configs.g1 import with_unitree_upper_body_pd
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
    if 'training' in cfg and cfg['training']['rollout_steps'] < 2:
        raise ValueError('training.rollout_steps must be >= 2')
    if policy.get('ippo', {}).get('time_limit_bootstrap') is not True:
        raise ValueError('policy.ippo.time_limit_bootstrap must be true')
    control = policy.get('control', {})
    if not isinstance(control, dict) or set(control) - {'pd_profile', 'action_rate_limits'}:
        raise ValueError('policy.control accepts pd_profile and action_rate_limits')
    if control.get('pd_profile') not in (None, 'unitree_rl_lab'):
        raise ValueError('policy.control.pd_profile must be unitree_rl_lab or null')
    if 'distributed' in cfg:
        from policy.skrl.distributed import validate_config

        validate_config(cfg)
    return cfg


def _resume_policy_matches(saved, requested, num_stages, *, task_name='chairman'):
    saved_settings, requested_settings = saved.copy(), requested.copy()
    for settings in (saved_settings, requested_settings):
        settings.pop('control', None)
        settings.pop('reward_weights', None)
    if saved_settings != requested_settings:
        return False
    if saved.get('reward_weights', {}) == requested.get('reward_weights', {}):
        return True

    # Older checkpoints may rely on the same weights through the task defaults.
    from utils.rewards import RewardManager
    rewards = importlib.import_module(f'task.{task_name}.rewards')

    return (RewardManager(saved, num_stages, 'cpu', task_module=rewards).weights
            == RewardManager(requested, num_stages, 'cpu', task_module=rewards).weights)


def run(cfg, *, env_factory=None, policy_factory=None, read_checkpoint=None):
    if 'distributed' in cfg:
        from policy.skrl.distributed import DistributedRun

        with DistributedRun.from_config(cfg) as distributed:
            return _run(cfg, env_factory, policy_factory, read_checkpoint, distributed=distributed)
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        raise ValueError('Use chairman_skrl/big_train for distributed training')
    return _run(cfg, env_factory, policy_factory, read_checkpoint)


def _run(cfg, env_factory, policy_factory, read_checkpoint, *, distributed=None):
    # Keep --print-config independent of skrl and Genesis installation/import.
    from env.chairman_env_sk import ChairmanEnvSK
    if policy_factory is None:
        from policy.skrl.ippo import SkrlIPPO, checkpoint_metadata
        policy_factory, read_checkpoint = SkrlIPPO, checkpoint_metadata

    if distributed is not None:
        distributed.check_collectives()

    seed = cfg['environment']['seed']
    if distributed is not None:
        seed += distributed.rank
    seed_all(seed)
    mode = cfg['mode']
    debug = cfg.get('debug', False)
    policy_config = deepcopy(cfg['policy'])
    rollout_steps = cfg.get('training', {}).get('rollout_steps', 32)
    task_name = cfg.get('task', 'chairman')
    checkpoint = None
    if debug:
        directory = project_path(cfg['output_directory'])
        checkpoints = [(0, None)]
        if mode == 'eval_video' and shutil.which('ffmpeg') is None:
            raise FileNotFoundError('Video recording requires ffmpeg')
    elif mode == 'train':
        if cfg['training']['checkpoint']:
            checkpoint = project_path(cfg['training']['checkpoint'])
            metadata = read_checkpoint(checkpoint)
            saved_policy = metadata['policy_config']
            if (metadata.get('task_name', 'chairman') != task_name or
                    metadata['rollout_steps'] != rollout_steps or not _resume_policy_matches(
                        saved_policy, policy_config, len(cfg['environment']['stage_time_limits']), task_name=task_name)):
                raise ValueError('Resume configuration must match the saved task, policy and rollout_steps')
            policy_config = saved_policy
    else:
        directory = project_path(cfg['evaluation']['model_directory'])
        if mode == 'eval':
            checkpoints = discover_checkpoints(directory, cfg['evaluation']['checkpoint_pattern'])
            metadata = read_checkpoint(checkpoints[0][1])
        else:
            if shutil.which('ffmpeg') is None:
                raise FileNotFoundError('Video recording requires ffmpeg')
            checkpoint = Path(cfg['video']['checkpoint']).expanduser()
            checkpoint = checkpoint if checkpoint.is_absolute() else directory / checkpoint
            metadata = read_checkpoint(checkpoint)
        # Use the trained architecture, input selections, algorithm and rewards.
        policy_config = metadata['policy_config']
        rollout_steps = metadata['rollout_steps']
        task_name = metadata.get('task_name', 'chairman')
    cfg = {**cfg, 'task': task_name}
    scenario = make_run_scenario(cfg)
    if distributed is not None:
        snapshot_directory = scenario.snapshot_directory
        if scenario.enable_disk_load or scenario.enable_disk_save:
            snapshot_directory = Path(snapshot_directory) / f'rank_{distributed.rank}'
        scenario = replace(scenario, num_envs=scenario.num_envs // distributed.world_size,
                           seed=seed, snapshot_directory=snapshot_directory)
    control = policy_config.get('control', {})
    if control.get('pd_profile') == 'unitree_rl_lab':
        scenario = replace(scenario, robot=with_unitree_upper_body_pd(scenario.robot))
    options = dict(policy_config=policy_config, decimation=cfg['environment']['decimation'],
                   action_rate_limits=control.get('action_rate_limits'),
                   motion_checkpoint=project_path(cfg['environment']['motion_checkpoint']))
    if debug:
        options.update(debug=True, debug_command=cfg['debug_actions']['command'],
                       debug_joint_positions=cfg['debug_actions']['joint_positions'])
    elif 'augmentation' in cfg:
        augmentation = cfg['augmentation']
        options.update(observation_noise=augmentation.get('observations'),
                       action_noise=augmentation.get('actions'))
    if mode == 'eval_video':
        options['auto_reset'] = not cfg['video']['stop_on_done']
    with (env_factory or ChairmanEnvSK)(scenario, **options) as env, ExitStack() as stack:
        if distributed is not None and env.device != distributed.device:
            raise RuntimeError(f'Genesis uses {env.device}, expected {distributed.device} for rank {distributed.rank}')
        if distributed is not None:
            print(f"Rank {distributed.rank}: Genesis scene ready on {env.device} "
                  f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')})", flush=True)
        policy = policy_factory(env, policy_config, rollout_steps=rollout_steps, training=mode == 'train')
        if mode == 'train':
            primary = distributed is None or distributed.is_primary
            label = f"{cfg['training']['model_name']}{'_debug' if debug else ''}"
            output = project_path(cfg['output_directory']) / f'{label}_{stamp()}' if primary else None
            if primary:
                output.mkdir(parents=True, exist_ok=False)
                (output / 'config.yaml').write_text(yaml.safe_dump({**cfg, 'policy': policy_config}, sort_keys=False))
                (output / 'policy_config.yaml').write_text(yaml.safe_dump(policy_config, sort_keys=False))
            if checkpoint is not None:
                policy.load(checkpoint, training=True, restore_rng=distributed is None)
                if distributed is not None:
                    distributed.restore_rng(metadata)
            # Resume continues weights/optimizers/counters from a fresh environment reset.
            env.reset()
            def save():
                rng_states = distributed.gather_rng() if distributed is not None else None
                if not primary:
                    return None
                path = output / f'checkpoint_{policy.env_steps:012d}.pt'
                policy.save(path, distributed_rng_states=rng_states)
                return path
            last_checkpoint = None if debug else save()
            monitor = (stack.enter_context(TrainingTensorBoard(
                output / 'tensorboard' if primary else None, env.core, distributed=distributed))
                       if cfg['training'].get('tensorboard', True) else None)
            iterations = cfg['training']['iterations']
            if primary:
                print(f"{'Debug' if debug else 'Training'} output: {output}", flush=True)
                if distributed is not None:
                    print(f'{distributed.world_size} GPUs | {env.num_envs:,} environments per GPU', flush=True)
                console = TrainingConsole(iterations, policy.env_steps)
            for iteration in range(1, iterations + 1):
                diagnostics = {} if monitor else None
                if monitor:
                    monitor.begin_iteration()
                metrics = policy.train_iteration(on_step=monitor.observe_step if monitor else None,
                                                 diagnostics=diagnostics)
                if distributed is not None:
                    policy.env_steps += env.num_envs * rollout_steps * (distributed.world_size - 1)
                    distributed.mean_policy_metrics(metrics)
                telemetry = monitor.write(policy.updates, policy.env_steps, metrics, diagnostics) if monitor else None
                if primary:
                    row = dict(update=policy.updates, env_steps=policy.env_steps, policies=metrics)
                    with (output / 'metrics.jsonl').open('a') as handle:
                        handle.write(json.dumps(row) + '\n')
                if not debug and policy.updates % cfg['training']['save_interval'] == 0:
                    last_checkpoint = save()
                if primary:
                    snapshots = (monitor.snapshot_counts if distributed is not None and monitor
                                 else env.core.curriculum.snapshot_counts)
                    console.update(iteration, row, telemetry=telemetry, snapshots=snapshots, checkpoint=last_checkpoint)
            if not debug:
                final_checkpoint = save()
                if primary:
                    print(f'Checkpoint: {final_checkpoint}', flush=True)
            return output
        if mode == 'eval':
            settings = cfg['evaluation']
            output = (project_path(settings['output_directory']) if settings['output_directory']
                      else directory / f'evaluation_{stamp()}')
            output.mkdir(parents=True, exist_ok=False)
            (output / 'config.yaml').write_text(yaml.safe_dump({**cfg, 'policy': policy_config}, sort_keys=False))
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
            family = 'chairman_skrl' if policy_config['name'] == 'skrl_ippo' else policy_config['name']
            write_evaluation(output, summaries, episodes, scenario.num_stages, family)
            print(f'Evaluation output: {output}', flush=True)
            return output
        if not debug:
            policy.load(checkpoint)
        settings = cfg['video']
        name = f"{'debug' if debug else checkpoint.stem}_{settings['view']}_{stamp()}"
        output = project_path(settings['output']) if settings['output'] else directory / 'videos' / f'{name}.mp4'
        diagnostic_directory = None
        if settings.get('diagnostic_graphs', False):
            checkpoint_directory = directory if debug else checkpoint.parent
            diagnostic_directory = checkpoint_directory / 'diagnostic' / name
        record_video(env.core, policy, settings, output, diagnostic_directory=diagnostic_directory)
        print(f'Video: {output}', flush=True)
        return output
