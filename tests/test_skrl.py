from copy import deepcopy
from dataclasses import fields, is_dataclass
from pathlib import Path
import json
import subprocess
import sys

import pytest
import torch

pytest.importorskip('skrl')

from env.chairman_env import ChairmanEnv
from env.chairman_env_sk import ChairmanEnvSK
from policy.layout import ACTION_GROUPS, observation_fields
from policy.skrl.ippo import SkrlIPPO, checkpoint_metadata
from policy.skrl.run import load_config, run
from test_chairman_env import FakeSimulation, FakeWalker
from utils.config import ROOT
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@pytest.fixture(autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def tiny_config(config='train'):
    cfg = load_config(f'chairman_skrl/{config}', [
        'environment.backend=cpu', 'environment.headless=true', 'environment.num_envs=2'])
    if config == 'train':
        cfg['training'].update(iterations=1, rollout_steps=2, save_interval=1)
    cfg['policy']['ippo'].update(learning_epochs=1, mini_batches=1)
    for settings in cfg['policy']['policies'].values():
        settings.update(actor_hidden_dims=[8], critic_hidden_dims=[8])
    cfg['policy']['policies']['waist']['critic_observations'] = ['base_height']
    return cfg


def factory(scenario, *, policy_config, **options):
    sim = FakeSimulation()
    if scenario.num_envs == 1:
        def trim(value):
            if isinstance(value, torch.Tensor):
                return value[:1].clone()
            if is_dataclass(value):
                for field in fields(value):
                    setattr(value, field.name, trim(getattr(value, field.name)))
            elif isinstance(value, dict):
                return {key: trim(item) for key, item in value.items()}
            return value
        for state in (sim.initial, sim.state):
            trim(state)
            state.num_envs = 1
        reset = sim.reset
        sim.reset = lambda scene=None, env_ids=None, return_state=True: reset(
            scene, torch.arange(1) if env_ids is None else env_ids, return_state)
    for state in (sim.initial, sim.state):
        links = state.robot.links
        links.names += ('left_hand_palm_link',)
        for field in ('position', 'quaternion', 'linear_velocity', 'angular_velocity'):
            values = getattr(links, field)
            setattr(links, field, torch.cat((values, values[:, :1].clone()), dim=1))
    options.pop('motion_checkpoint', None)
    debug_options = {key: options.pop(key) for key in ('debug', 'debug_command', 'debug_joint_positions')
                     if key in options}
    core = ChairmanEnv(scenario, simulation=sim, walker=FakeWalker(),
                       observation_fields=observation_fields(policy_config), reward_config=policy_config, **options)
    return ChairmanEnvSK(scenario, policy_config, environment=core, **debug_options)


def environment(cfg=None, **kwargs):
    from utils.experiment import make_run_scenario
    cfg = tiny_config() if cfg is None else cfg
    return factory(make_run_scenario(cfg), policy_config=cfg['policy'], **kwargs)


def test_training_reward_weights_apply_yaml_and_cli_edits():
    cfg = tiny_config()
    expected = {policy: {term: weight for term, weight in weights.items() if weight != 0}
                for policy, weights in cfg['policy']['reward_weights'].items()}
    assert environment(cfg).core.reward_manager.weights == expected

    edited = load_config('chairman_skrl/train', [
        'environment.backend=cpu', 'environment.num_envs=2',
        'policy.reward_weights.left_arm.PolicyDeltaAction_left_arm=-0.05',
        'policy.reward_weights.waist.WaistVelocityPenalty=0.0',
    ])
    expected['left_arm']['PolicyDeltaAction_left_arm'] = -.05
    expected['waist'].pop('WaistVelocityPenalty')
    assert environment(edited).core.reward_manager.weights == expected


@pytest.mark.parametrize('config, sections', [
    ('train', {'training'}),
    ('eval', {'evaluation'}),
    ('video', {'evaluation', 'video'}),
])
def test_skrl_run_config_contains_its_mode_settings(config, sections):
    cfg = load_config(f'chairman_skrl/{config}')
    assert cfg.keys() & {'training', 'evaluation', 'video'} == sections


def test_big_train_is_opt_in_and_launches_the_configured_worker_count(monkeypatch):
    from policy.skrl import distributed

    assert 'distributed' not in load_config('chairman_skrl/train')
    overrides = ['distributed.num_gpus=3', 'environment.num_envs=15000']
    big = load_config('chairman_skrl/big_train', overrides)
    assert big['distributed']['num_gpus'] == 3
    with pytest.raises(ValueError, match='must be divisible'):
        load_config('chairman_skrl/big_train', ['environment.num_envs=15001'])
    with pytest.raises(ValueError, match='nccl_p2p must be boolean or null'):
        load_config('chairman_skrl/big_train', ['distributed.nccl_p2p=1'])

    commands = []
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 3)
    monkeypatch.setattr(distributed.subprocess, 'call', lambda argv: commands.append(argv) or 0)
    assert distributed.launch('chairman_skrl/big_train', overrides, 3) == 0
    assert commands[0][1:6] == ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=3']
    assert commands[0][-3:] == ['chairman_skrl/big_train', *overrides]
    with pytest.raises(ValueError, match='only 3 CUDA GPUs'):
        distributed.launch('chairman_skrl/big_train', (), 4)


@pytest.mark.parametrize('visible, expected', [(None, '1'), ('3,7', '7'), ('GPU-first,GPU-second', 'GPU-second')])
@pytest.mark.parametrize('nccl_p2p, p2p_disable', [('null', '1'), ('false', '1'), ('true', '0')])
def test_big_train_second_worker_uses_one_visible_gpu(monkeypatch, visible, expected, nccl_p2p, p2p_disable):
    import os
    from policy.skrl.distributed import DistributedRun

    for key, value in (('RANK', '1'), ('LOCAL_RANK', '1'), ('WORLD_SIZE', '2'), ('LOCAL_WORLD_SIZE', '2')):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible or '')
    if visible is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    monkeypatch.setenv('QD_VISIBLE_DEVICE', '1')
    monkeypatch.setenv('NCCL_P2P_DISABLE', '0' if nccl_p2p == 'false' else '1')
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)

    def set_device(index):
        assert index == 0
        assert os.environ['CUDA_VISIBLE_DEVICES'] == expected
        assert os.environ['QD_VISIBLE_DEVICE'] == os.environ['LOCAL_RANK'] == '0'
        assert os.environ['NCCL_P2P_DISABLE'] == p2p_disable

    monkeypatch.setattr(torch.cuda, 'set_device', set_device)
    cfg = load_config('chairman_skrl/big_train', [f'distributed.nccl_p2p={nccl_p2p}'])
    worker = DistributedRun.from_config(cfg)
    assert (worker.rank, worker.world_size, worker.device) == (1, 2, torch.device('cuda:0'))
    assert os.environ['RANK'] == '1'


def test_adapter_six_agent_shapes_latent_actions_and_single_physics_step():
    env = environment()
    obs, info = env.reset()
    assert set(obs) == set(ACTION_GROUPS) == set(env.state())
    assert env.state()['waist'].shape == (2, 1)
    latent = torch.linspace(-2., 2., 34).expand(2, -1)
    mapped = env.combine_actions({name: latent[:, ids] for name, ids in env.action_indices.items()})
    low, high = env.core.action_space.low, env.core.action_space.high
    torch.testing.assert_close(mapped, (low + high) / 2 + (high - low) / 2 * latent.tanh())
    actions = {name: torch.full((2, len(group)), 10.) for name, group in ACTION_GROUPS.items()}
    combined = env.combine_actions(actions)
    assert combined.shape == (2, 34)
    assert (combined <= env.core.action_space.high).all()
    assert (combined >= env.core.action_space.low).all()
    before = env.core.sim.steps
    next_obs, rewards, terminated, truncated, infos = env.step(actions)
    assert env.core.sim.steps - before == env.core.decimation
    for name in obs:
        assert next_obs[name].shape == obs[name].shape
        assert rewards[name].shape == terminated[name].shape == truncated[name].shape == (2, 1)
        assert rewards[name].device == env.device
        assert terminated[name].dtype == torch.bool
    assert not any(value.any() for value in info['reset_rewards'].values())
    with pytest.raises(ValueError, match='six'):
        env.step({'waist': actions['waist']})


def test_real_skrl_ippo_updates_all_six_actors_critics_and_optimizers(tmp_path):
    cfg = tiny_config()
    env = environment(cfg)
    env.reset()
    policy = SkrlIPPO(env, cfg['policy'], rollout_steps=2)
    from skrl.multi_agents.torch.ippo import IPPO
    assert isinstance(policy.agent, IPPO)
    assert len(policy.agent.optimizers) == len(policy.agent.memories) == 6
    before = {name: {key: value.clone() for key, value in model['policy'].state_dict().items()}
              for name, model in policy.agent.models.items()}
    values_before = {name: {key: value.clone() for key, value in model['value'].state_dict().items()}
                     for name, model in policy.agent.models.items()}
    metrics = policy.train_iteration()
    assert policy.updates == 1 and policy.env_steps == 4 and policy.timesteps == 2
    for name in ACTION_GROUPS:
        assert any(not torch.equal(value, before[name][key])
                   for key, value in policy.models[name].state_dict().items())
        assert any(not torch.equal(value, values_before[name][key])
                   for key, value in policy.agent.values[name].state_dict().items())
        assert policy.agent.optimizers[name].state
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics[name].values())
    path = tmp_path / 'checkpoint_000000000004.pt'
    policy.save(path)
    assert checkpoint_metadata(path)['kind'] == 'chairman_skrl_ippo'
    expected = policy.act(env.core.get_observations())[0]
    resumed_env = environment(cfg)
    resumed = SkrlIPPO(resumed_env, cfg['policy'], rollout_steps=2)
    resumed.load(path, training=True)
    torch.testing.assert_close(resumed.act(env.core.get_observations())[0], expected)
    assert resumed.updates == 1 and resumed.env_steps == 4
    assert all(optimizer.state for optimizer in resumed.agent.optimizers.values())
    resumed_env.reset()
    resumed.train_iteration()
    assert resumed.updates == 2 and resumed.env_steps == 8
    other = tiny_config()
    other['policy']['policies']['waist']['observations'] = ['stage']
    incompatible = SkrlIPPO(environment(other), other['policy'], rollout_steps=2)
    with pytest.raises(ValueError, match='match'):
        incompatible.load(path)


def test_timeout_bootstrap_uses_terminal_values_and_does_not_mutate_env_rewards():
    cfg = tiny_config()
    cfg['policy']['ippo']['discount_factor'] = .9
    env = environment(cfg)
    env.reset()
    env.core.checker.limits.fill_(.019)
    policy = SkrlIPPO(env, cfg['policy'], rollout_steps=2)
    for model in policy.agent.values.values():
        for parameter in model.parameters():
            parameter.data.zero_()
        model.net[-1].bias.data.fill_(2.)
    observations = env.split_observations(env.core.get_observations())
    states = env.state()
    with torch.no_grad():
        actions, _ = policy.agent.act(observations, states, timestep=0, timesteps=2)
        next_obs, rewards, terminated, truncated, infos = env.step(actions)
        assert infos['done'].all() and all(value.all() for value in truncated.values())
        # Make reset-state inputs visibly different; bootstrap selection must
        # retain the captured terminal inputs for critics as well as actors.
        reset_obs = {name: torch.full_like(value, 999.) for name, value in next_obs.items()}
        reset_states = {name: torch.full_like(value, 999.) for name, value in env.state().items()}
        terminal_obs, terminal_states = env.bootstrap_inputs(reset_obs, reset_states, infos)
        for name in observations:
            torch.testing.assert_close(terminal_obs[name], infos['terminal_observations'][name])
            torch.testing.assert_close(terminal_states[name], infos['terminal_states'][name])
        raw = {name: value.clone() for name, value in rewards.items()}
        policy.agent.record_transition(
            observations=observations, states=states, actions=actions,
            rewards={name: value.clone() for name, value in rewards.items()},
            next_observations=terminal_obs, next_states=terminal_states,
            terminated=terminated, truncated=truncated, infos=infos, timestep=0, timesteps=2)
        for name in rewards:
            torch.testing.assert_close(rewards[name], raw[name])
            torch.testing.assert_close(env.core.rewards[name], raw[name].squeeze(-1))
            stored = policy.agent.memories[name].get_tensor_by_name('rewards')[0]
            torch.testing.assert_close(stored, raw[name] + 1.8)


def test_config_cli_and_full_train_resume_eval_pipeline(tmp_path, capsys):
    from configs.g1 import G1_CONFIG, LEG_JOINT_NAMES

    def control_factory(scenario, **options):
        assert scenario.robot.kp['waist_yaw_joint'] == 200.
        for joint in ('waist_roll_joint', 'waist_pitch_joint'):
            assert scenario.robot.kp[joint] == G1_CONFIG.kp[joint]
            assert scenario.robot.kd[joint] == G1_CONFIG.kd[joint]
        assert scenario.robot.kp['left_shoulder_pitch_joint'] == 40.
        assert scenario.robot.kd['right_elbow_joint'] == 1.
        for joint in LEG_JOINT_NAMES:
            assert scenario.robot.kp[joint] == G1_CONFIG.kp[joint]
            assert scenario.robot.kd[joint] == G1_CONFIG.kd[joint]
        assert options['action_rate_limits'] == [4., 1.5, 1.5, 3.]
        return factory(scenario, **options)

    cfg = tiny_config()
    cfg['output_directory'] = str(tmp_path)
    directory = run(cfg, env_factory=control_factory)
    console = capsys.readouterr().out
    assert 'Actor loss' in console and 'Critic loss' in console
    assert 'Last checkpoint checkpoint_000000000004.pt' in console
    checkpoint = directory / 'checkpoint_000000000004.pt'
    assert checkpoint.is_file() and (directory / 'metrics.jsonl').is_file()
    assert checkpoint_metadata(checkpoint)['policy_config']['reward_weights'] == cfg['policy']['reward_weights']
    assert len(json.loads((directory / 'metrics.jsonl').read_text())['policies']) == 6
    events = EventAccumulator(str(directory / 'tensorboard')).Reload()
    assert events.Scalars('policies/walking/reward_mean')[0].step == 4
    assert events.Scalars('policies/walking/latent_action_std')[0].value > 0
    cfg['training']['checkpoint'] = str(checkpoint)
    cfg['policy'].pop('control')
    resumed = run(cfg, env_factory=control_factory)
    assert (resumed / 'checkpoint_000000000008.pt').is_file()
    events = EventAccumulator(str(resumed / 'tensorboard')).Reload()
    assert events.Scalars('training/update')[0].value == 2
    assert events.Scalars('training/update')[0].step == 8
    evaluation = tiny_config('eval')
    evaluation['evaluation'].update(model_directory=str(resumed), episodes=2, total_step_cap=2)
    evaluation['policy'].pop('control')
    output = run(evaluation, env_factory=control_factory)
    assert (output / 'eval_ppo_summary.csv').is_file()
    assert (output / 'eval_ppo_episodes.csv').is_file()
    assert len(list(output.glob('*.png'))) == 6
    result = subprocess.run(
        [sys.executable, str(ROOT / 'main_skrl.py'), 'chairman_skrl/train',
         'environment.num_envs=2', '--no-headless', '--print-config'],
        cwd=tmp_path, capture_output=True, text=True, check=True)
    import yaml
    printed = yaml.safe_load(result.stdout)
    assert printed['environment']['num_envs'] == 2
    assert printed['environment']['headless'] is False
    assert len(printed['policy']['policies']) == 6


def test_video_path_loads_checkpoint_and_records_new_policy_outputs(tmp_path, monkeypatch):
    cfg = tiny_config()
    env = environment(cfg)
    policy = SkrlIPPO(env, cfg['policy'], rollout_steps=2)
    checkpoint = tmp_path / 'checkpoint_000000000000.pt'
    policy.save(checkpoint)
    cfg = tiny_config('video')
    cfg['evaluation']['model_directory'] = str(tmp_path)
    cfg['video'].update(checkpoint=checkpoint.name, output=str(tmp_path / 'video.mp4'), diagnostic_graphs=True)
    from policy.skrl import run as module
    def record(core, loaded, settings, output, *, diagnostic_directory):
        assert diagnostic_directory.parent == checkpoint.parent / 'diagnostic'
        assert diagnostic_directory.name.startswith(checkpoint.stem)
        obs, _ = core.reset()
        actions, _ = loaded.act(obs)
        assert actions.shape == (1, 34)
        core.step(actions)
        Path(output).write_bytes(b'fake-video')
    monkeypatch.setattr(module, 'record_video', record)
    monkeypatch.setattr(module.shutil, 'which', lambda _: '/usr/bin/ffmpeg')
    assert run(cfg, env_factory=factory).read_bytes() == b'fake-video'


def test_debug_actions_initial_pose_named_overrides_and_walking_command():
    env = environment(debug=True)
    env.reset()
    actions = env.debug_actions()
    robot = env.core.scenario.robot
    initial = dict(zip(robot.joint_names, robot.initial_joint_positions))
    expected = actions.new_tensor([initial[name] for name in env.core.action_names[:-3]])
    torch.testing.assert_close(actions[:, :-3], expected.expand(2, -1))
    torch.testing.assert_close(actions[:, -3:], actions.new_tensor([.3, 0., 0.]).expand(2, -1))
    custom = env.debug_actions({'waist_yaw_joint': .1}, command=[[.2, -.1, .1], [-.2, 0., -.1]])
    env.step(custom)
    torch.testing.assert_close(env.core.previous_action, custom)
    torch.testing.assert_close(env.core.walker.calls[-1], custom[:, -3:])
    joints = env.core.state.robot.joints
    for i, name in enumerate(env.core.action_names[:-3]):
        torch.testing.assert_close(env.core.last_joint_targets[:, joints.names.index(name)], custom[:, i])
    torch.testing.assert_close(env.debug_actions(), actions)  # per-call overrides do not mutate defaults
    with pytest.raises(ValueError, match='legs'):
        env.debug_actions({'left_knee_joint': .1})
    with pytest.raises(ValueError, match='shape'):
        env.debug_actions(command=[.3, 0.])
    with pytest.raises(ValueError, match='finite'):
        env.debug_actions(command=[float('nan'), 0., 0.])
    with pytest.raises(ValueError, match='limits'):
        env.debug_actions(command=[100., 0., 0.])


def test_debug_bypasses_policy_and_learning(monkeypatch):
    cfg = tiny_config()
    env = environment(cfg, debug=True, debug_command=[.2, 0., 0.],
                      debug_joint_positions={'waist_yaw_joint': .1})
    env.reset()
    policy = SkrlIPPO(env, cfg['policy'], rollout_steps=2)
    def unexpected(*args, **kwargs):
        pytest.fail('Debug must bypass policy inference, transitions and optimizer updates')
    for name in ('act', 'record_transition', 'pre_interaction', 'post_interaction'):
        monkeypatch.setattr(policy.agent, name, unexpected)
    for model in policy.models.values():
        monkeypatch.setattr(model, 'compute', unexpected)
    before = {name: {role: {key: value.clone() for key, value in model.state_dict().items()}
                           for role, model in models.items()}
              for name, models in policy.agent.models.items()}
    torch.testing.assert_close(policy.act(env.core.get_observations())[0], env.debug_actions())
    metrics = policy.train_iteration()
    assert policy.updates == 0 and policy.env_steps == 4
    assert all(set(values) == {'reward_mean'} for values in metrics.values())
    assert all(not optimizer.state for optimizer in policy.agent.optimizers.values())
    torch.testing.assert_close(env.core.previous_action, env.debug_actions())
    for name, models in policy.agent.models.items():
        for role, model in models.items():
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name][role][key], rtol=0, atol=0)


@pytest.mark.parametrize('config', ['train', 'eval', 'video'])
def test_debug_runner_requires_no_checkpoint(config, tmp_path, monkeypatch):
    cfg = tiny_config(config)
    cfg.update(debug=True, output_directory=str(tmp_path))
    if config == 'train':
        cfg['training']['checkpoint'] = '/nonexistent/checkpoint.pt'
    if config == 'eval':
        cfg['evaluation'].update(episodes=2, total_step_cap=2)
    if config == 'video':
        cfg['video']['diagnostic_graphs'] = False
    from policy.skrl import run as module
    def record(core, policy, settings, output, *, diagnostic_directory):
        assert diagnostic_directory is None
        obs, _ = core.reset()
        actions, _ = policy.act(obs)
        core.step(actions)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b'debug-video')
    monkeypatch.setattr(module, 'record_video', record)
    monkeypatch.setattr(module.shutil, 'which', lambda _: '/usr/bin/ffmpeg')
    output = run(cfg, env_factory=factory)
    if config == 'train':
        assert not list(output.glob('*.pt'))
        row = json.loads((output / 'metrics.jsonl').read_text())
        assert row['update'] == 0 and row['env_steps'] == 4
        events = EventAccumulator(str(output / 'tensorboard')).Reload()
        assert events.Scalars('policies/walking/reward_mean')[0].step == 4
        assert 'policies/walking/policy_loss' not in events.Tags()['scalars']
    elif config == 'eval':
        assert (output / 'eval_ppo_summary.csv').is_file()
    else:
        assert output.read_bytes() == b'debug-video'


def test_genesis_training_evaluation_and_video(request, tmp_path):
    if not request.config.getoption('--run-genesis'):
        pytest.skip('Use --run-genesis for physical IPPO training, evaluation and video')
    cfg = tiny_config()
    cfg['environment'].update(backend='cuda', stage_time_limits=[.03] * 6)
    cfg['output_directory'] = str(tmp_path)
    directory = run(cfg)
    checkpoint = directory / 'checkpoint_000000000004.pt'
    assert checkpoint_metadata(checkpoint)['updates'] == 1
    evaluation = tiny_config('eval')
    evaluation['environment'].update(backend='cuda', stage_time_limits=[.03] * 6)
    evaluation['evaluation'].update(model_directory=str(directory), episodes=2, total_step_cap=2)
    assert len(list(run(evaluation).glob('*.png'))) == 6
    for view in ('third_person', 'robot'):
        video = tiny_config('video')
        video['environment'].update(backend='cuda', stage_time_limits=[.03] * 6)
        video['evaluation']['model_directory'] = str(directory)
        video['video'].update(checkpoint=checkpoint.name, view=view, seconds=.06, width=64, height=64,
                              table=False, render_GS=False)
        path = run(video)
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
             'stream=width,height,nb_frames', '-of', 'json', str(path)],
            capture_output=True, text=True, check=True)
        stream = json.loads(probe.stdout)['streams'][0]
        assert (stream['width'], stream['height']) == (64, 64)
        assert int(stream['nb_frames']) >= 2
