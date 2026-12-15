from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import PIL
import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from core import LinkState
from env.chairman_env import ChairmanEnv
from policy.ppo.multi_ppo import load_policy_config
from utils.evaluation import discover_checkpoints, evaluate_checkpoint, write_evaluation
from utils.experiment import load_run_config, make_run_scenario, run_experiment
from utils.training_console import TrainingConsole
from utils.video import robot_camera_pose
from test_chairman_env import FakeSimulation, FakeWalker


def factory(scenario, **kwargs):
    sim = FakeSimulation()
    for state in (sim.state,sim.initial):
        links = state.robot.links
        links.names += ("left_hand_palm_link",)
        links.position = torch.cat((links.position,links.position[:, :1]),dim=1)
        links.quaternion = torch.cat((links.quaternion,links.quaternion[:, :1]),dim=1)
        links.linear_velocity = torch.cat((links.linear_velocity,links.linear_velocity[:, :1]),dim=1)
        links.angular_velocity = torch.cat((links.angular_velocity,links.angular_velocity[:, :1]),dim=1)
    kwargs.pop('motion_checkpoint')
    return ChairmanEnv(scenario,simulation=sim,walker=FakeWalker(),**kwargs)


@pytest.mark.parametrize('control_dt,fps',[(.02,50),(.05,20),(.05,25),(.05,50)])
@pytest.mark.parametrize('stop_on_done', [False,True])
def test_video_duration_across_episode_termination(monkeypatch,capsys,stop_on_done,control_dt,fps):
    from utils import experiment
    frames = []
    class Writer:
        def __init__(self,*args,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def add(self,frame): frames.append(frame)
    monkeypatch.setattr(experiment,'FFmpegVideoWriter',Writer)
    monkeypatch.setattr(experiment,'update_evaluation_camera',lambda *args: None)
    env = SimpleNamespace(control_dt=control_dt,steps=0,last_step_info={},
        scenario=SimpleNamespace(num_stages=1), state=SimpleNamespace(stage=torch.zeros(1, dtype=torch.long)),
        reset=lambda **kwargs: (torch.zeros(1,1), {'waist': torch.zeros(1)}),
        sim=SimpleNamespace(get_camera_state=lambda *args,**kwargs:
                            SimpleNamespace(rgb=torch.zeros(2,2,3,dtype=torch.uint8))))
    def step(actions):
        env.steps += 1
        env.last_step_info={'done':torch.tensor([True])}
        return torch.zeros(1,1), {'waist': torch.zeros(1)}
    env.step=step
    policy=SimpleNamespace(act=lambda *args,**kwargs: (torch.zeros(1,1),{}))
    settings=dict(fps=fps,seconds=.4,width=2,height=2,stop_on_done=stop_on_done,table=False)
    experiment.record_video(env,policy,settings,Path('unused.mp4'))
    expected_steps=1 if stop_on_done else round(settings['seconds']/control_dt)
    assert env.steps==expected_steps
    if not stop_on_done:
        assert len(frames)==round(settings['seconds']*fps)
        assert len(frames)/fps==pytest.approx(env.steps*control_dt)
    else:
        assert len(frames)>=2
    assert all(frame.shape == (2, 2, 3) for frame in frames)
    assert ('Recording stopped' in capsys.readouterr().out)==stop_on_done


@pytest.mark.parametrize("terminal_step", [3, None])
def test_student_fpv_uses_observed_images_on_genesis_video_timeline(monkeypatch, tmp_path, terminal_step):
    from utils import experiment

    frames = {}

    class Writer:
        def __init__(self, path, *, width, height, fps):
            self.path = path.name
            assert (width, height, fps) == ((4, 2, 50) if self.path == "genesis.mp4" else (2, 4, 50))
            frames[self.path] = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def add(self, frame):
            frames[self.path].append(int(frame[0, 0, 0]))

    monkeypatch.setattr(experiment, "FFmpegVideoWriter", Writer)
    monkeypatch.setattr(experiment, "update_evaluation_camera", lambda *_: None)
    state = SimpleNamespace(stage=torch.zeros(1, dtype=torch.long), step_count=0)
    env = SimpleNamespace(
        control_dt=.02, scenario=SimpleNamespace(num_stages=1), state=state,
        reset=lambda **_: (None, {}),
        sim=SimpleNamespace(get_camera_state=lambda *_, **__:
                            SimpleNamespace(rgb=torch.full((2, 4, 3), state.step_count, dtype=torch.uint8))),
    )
    rgb = None

    def act(*_, **__):
        nonlocal rgb
        if state.step_count % 2 == 0:
            rgb = torch.full((4, 2, 3), 10 + state.step_count, dtype=torch.uint8)
        return None, {"student_rgb": rgb}

    def step(_):
        state.step_count += 1
        env.last_step_info = {"done": torch.tensor([state.step_count == terminal_step])}
        return None, {}

    env.step = step
    experiment.record_video(env, SimpleNamespace(act=act), dict(seconds=.12, fps=50, stop_on_done=True),
                            tmp_path / "genesis.mp4", student_video_output=tmp_path / "genesis_gs_fpv.mp4")
    assert frames["genesis.mp4"] == ([0, 1, 2, 3] if terminal_step else [0, 1, 2, 3, 4, 5])
    assert frames["genesis_gs_fpv.mp4"] == ([10, 10, 12, 12] if terminal_step else [10, 10, 12, 12, 14, 14])


def test_video_table_shows_applied_targets_and_feedback_in_joint_order(monkeypatch, tmp_path):
    from configs.g1 import G1_CONFIG, UPPER_JOINT_NAMES
    from utils import experiment
    from utils.video_table import JointPositionTable

    frames = []
    panels = []
    closed = []

    class Window:
        def title(self, *_):
            pass

        def resizable(self, *_):
            pass

        def protocol(self, name, callback):
            assert name == "WM_DELETE_WINDOW"
            self.close_callback = callback

        def update(self):
            if len(panels) == 2:
                self.close_callback()

        def destroy(self):
            closed.append(True)

    photo = SimpleNamespace(paste=lambda panel: panels.append(np.asarray(panel)))
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        Tk=Window, TclError=RuntimeError, Label=lambda *_, **__: SimpleNamespace(pack=lambda: None)))
    monkeypatch.setattr(PIL, "ImageTk", SimpleNamespace(PhotoImage=lambda *_, **__: photo), raising=False)

    class Writer:
        def __init__(self, path, *, width, height, fps):
            self.shape = (height, width, 3)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def add(self, frame):
            assert frame.shape == self.shape
            frames.append(frame)

    monkeypatch.setattr(experiment, "FFmpegVideoWriter", Writer)
    camera = torch.full((64, 96, 3), 123, dtype=torch.uint8)
    names = tuple(reversed(G1_CONFIG.joint_names))
    position = torch.zeros(1, len(names))
    joints = SimpleNamespace(names=names, position=position)
    yaw = names.index("waist_yaw_joint")
    lower = [G1_CONFIG.joint_lower_limits[name] for name in UPPER_JOINT_NAMES]
    upper = [G1_CONFIG.joint_upper_limits[name] for name in UPPER_JOINT_NAMES]
    env = SimpleNamespace(
        control_dt=.02, scenario=SimpleNamespace(num_stages=1),
        state=SimpleNamespace(stage=torch.zeros(1, dtype=torch.long), robot=SimpleNamespace(joints=joints)),
        sim=SimpleNamespace(get_camera_state=lambda *_, **__: SimpleNamespace(rgb=camera)),
        action_names=UPPER_JOINT_NAMES + ("vx", "vy", "yaw_rate"),
        action_space=SimpleNamespace(low=torch.tensor(lower + [-.8, -.5, -1.57]),
                                     high=torch.tensor(upper + [.8, .5, 1.57])),
        last_joint_targets=position.clone(),
        reset=lambda **_: (None, {}),
    )

    steps = 0

    def step(_):
        nonlocal steps
        steps += 1
        position[0, yaw] = lower[0] + .25 * (upper[0] - lower[0])
        env.last_joint_targets[0, yaw] = lower[0] + .75 * (upper[0] - lower[0])
        env.last_step_info = {"done": torch.tensor([steps == 3])}
        return None, {}

    env.step = step
    policy = SimpleNamespace(act=lambda *_, **__: (torch.zeros(1, len(env.action_names)), {}))
    settings = dict(view="third_person", fps=25, seconds=.16, stop_on_done=True, table=True)
    experiment.record_video(env, policy, settings, tmp_path / "table.mp4")

    assert steps == 3 and closed == [True]
    assert len(frames) == 3
    for frame in frames:
        np.testing.assert_array_equal(frame, camera.numpy())
    initial, final = panels
    target_color, actual_color = JointPositionTable._TARGET, JointPositionTable._ACTUAL
    initial_rows = np.all(initial[64:] == target_color, axis=-1).any(axis=1)
    assert np.count_nonzero(initial_rows & ~np.r_[False, initial_rows[:-1]]) == len(UPPER_JOINT_NAMES)
    row = final[73]
    track_left, track_right = JointPositionTable._BAR_LEFT, JointPositionTable._BAR_RIGHT
    assert tuple(row[track_left + 12]) == actual_color
    assert tuple(row[(track_left + track_right) // 2]) != actual_color
    target_x = round(track_left + .75 * (track_right - track_left))
    assert tuple(row[target_x]) == target_color


@pytest.mark.parametrize("name, default", [("chairman_skrl/video", True), ("chairman/eval_ppo_video", False)])
def test_video_table_config_accepts_only_booleans(name, default):
    assert load_run_config(name)['video']['table'] is default
    assert load_run_config(name, ['video.table=true'])['video']['table'] is True
    assert load_run_config(name, ['video.table=false'])['video']['table'] is False
    with pytest.raises(ValueError, match=r'video\.table'):
        load_run_config(name, ['video.table=1'])


def test_video_reward_diagnostics_follow_first_episode_through_transition_and_reset(monkeypatch, tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    from utils import experiment

    assert load_run_config('chairman_skrl/video', ['video.diagnostic_graphs=false'])['video']['diagnostic_graphs'] is False
    assert load_run_config('chairman_skrl/video', ['video.diagnostic_graphs=true'])['video']['diagnostic_graphs']
    with pytest.raises(ValueError, match=r'video\.diagnostic_graphs'):
        load_run_config('chairman_skrl/video', ['video.diagnostic_graphs=1'])

    class Writer:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def add(self, _):
            pass

    monkeypatch.setattr(experiment, "FFmpegVideoWriter", Writer)
    monkeypatch.setattr(experiment, "update_evaluation_camera", lambda *_: None)
    rendered = {}
    summary_times = {}
    save_figure = FigureCanvasAgg.print_figure

    def inspect_figure(canvas, path, **kwargs):
        rendered[path.name] = (canvas.figure.texts[0].get_text(), {
            axis.get_title(loc="left"): axis.lines[0].get_ydata().tolist()
            for axis in canvas.figure.axes if axis.lines
        })
        if path.name == "policy_totals.png":
            summary_times.update({axis.get_title(loc="left"): axis.lines[0].get_xdata().tolist()
                                  for axis in canvas.figure.axes if axis.lines})
        return save_figure(canvas, path, **kwargs)

    monkeypatch.setattr(FigureCanvasAgg, "print_figure", inspect_figure)
    manager = SimpleNamespace(
        terms={"Progress": SimpleNamespace(stages=None), "Reach": SimpleNamespace(stages=(1,))},
        weights={"walking": {"Progress": 2.}, "left_arm": {"Progress": -.25, "Reach": 1.}},
    )
    env = SimpleNamespace(
        control_dt=.02, scenario=SimpleNamespace(num_stages=3), reward_manager=manager,
        state=SimpleNamespace(stage=torch.zeros(1, dtype=torch.long)),
        sim=SimpleNamespace(get_camera_state=lambda *_, **__: SimpleNamespace(rgb=torch.zeros(2, 2, 3, dtype=torch.uint8))),
        reset=lambda **_: (None, {}),
    )
    steps = 0

    def step(_):
        nonlocal steps
        steps += 1
        before = env.state.stage.clone()
        terminal = steps == 3
        changed = steps in (2, 5)
        if changed:
            env.state.stage[0] = 1 if steps == 2 else 2
        elif terminal:
            env.state.stage[0] = 0
        progress = torch.tensor([float(steps)])
        reach = 2 * progress * (before == 1)
        manager.last_components = {"Progress": progress, "Reach": reach}
        env.last_step_info = {
            "stage_before": before, "stage_after": env.state.stage.clone(), "stage_changed": torch.tensor([changed]),
            "done": torch.tensor([terminal]), "task_success": torch.tensor([False]), "timed_out": torch.tensor([False]),
            "failure_masks": {"chair_displacement": torch.tensor([terminal])},
        }
        return None, {"walking": 2 * progress, "left_arm": -.25 * progress + reach}

    env.step = step
    policy = SimpleNamespace(act=lambda *_, **__: (None, {}))
    directory = tmp_path / "diagnostic" / "recording"
    experiment.record_video(env, policy, dict(fps=50, seconds=.12, stop_on_done=False),
                            tmp_path / "videos" / "recording.mp4", diagnostic_directory=directory)
    assert steps == 6
    assert set(rendered) == {"stage_0.png", "stage_1.png", "policy_totals.png"}
    assert rendered["stage_0.png"][1] == {
        "Progress   (weight 2)": [1, 2], "Progress   (weight -0.25)": [1, 2],
    }
    assert rendered["stage_1.png"][1] == {
        "Progress   (weight 2)": [3], "Progress   (weight -0.25)": [3], "Reach   (weight 1)": [6],
    }
    assert rendered["policy_totals.png"][1] == {"walking": [2, 4, 6], "left_arm": [-.25, -.5, 5.25]}
    for times in summary_times.values():
        assert times == pytest.approx([.02, .04, .06])
    for path in directory.glob("*.png"):
        assert "chair displacement (stage 1, 0.06 s)" in rendered[path.name][0]
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.verify()


def test_config_modes_and_forced_video_single_world():
    assert load_run_config('chairman/train_ppo')['mode']=='train'
    assert load_run_config('chairman/eval_ppo')['mode']=='eval'
    video = load_run_config('chairman/eval_ppo_video',['environment.num_envs=16','environment.reset_curriculum=true'])
    assert video['environment']['num_envs']==1
    assert not video['environment']['reset_curriculum']
    assert not video['environment']['enable_disk_save']
    with pytest.raises(ValueError,match='view'):
        load_run_config('chairman/eval_ppo_video',['video.view=bad'])
    with pytest.raises(ValueError,match='decimation'):
        load_run_config('chairman/eval_ppo_video',['environment.decimation=0'])
    with pytest.raises(ValueError,match='20 Hz'):
        load_run_config('chairman/eval_ppo_video',['environment.decimation=3'])


def test_console_compares_with_previous_ten_rollouts(capsys):
    console = TrainingConsole(iterations=12, env_steps=0)
    for iteration in range(1, 13):
        console.update(iteration, {
            "update": iteration, "env_steps": iteration * 4,
            "policies": {"arm": {"reward_mean": iteration, "loss": -iteration}},
        })
    output = capsys.readouterr().out
    assert "1 (-)" in output
    assert "12 (+5.5)" in output
    assert "-12 (-5.5)" in output


@pytest.mark.parametrize("train,video", [
    ("chairman/train_ppo", "chairman/eval_ppo_video"),
    ("chairman_skrl/train", "chairman_skrl/video"),
])
def test_scene_uses_named_yaml_assets_and_cameras(train, video):
    overrides = ["environment.assets.chair.file=chair_v2.urdf"]
    cfg = load_run_config(train, overrides)
    cfg["environment"]["assets"]["table"] = dict(file="table.obj", morph="mesh",
                                                pose=dict(position=[1., 2., 3.]))
    scenario = make_run_scenario(cfg)
    assert [asset.file for asset in scenario.assets] == ["chair_v2.urdf", "table.obj"]
    assert scenario.assets[1].pose.position == (1., 2., 3.)
    assert scenario.cameras == ()

    cfg = load_run_config(video, [*overrides, "video.width=64", "video.height=null"])
    cfg["environment"]["cameras"]["side"] = dict(enabled=False, height=96, fov=40.,
                                                up=[0., 1., 0.])
    cfg["video"].update(camera="side", render_GS=False)
    scenario = make_run_scenario(cfg)
    camera, = scenario.cameras
    assert (camera.name, camera.width, camera.height, camera.fov) == ("side", 64, 96, 40.)
    assert camera.up == (0., 1., 0.)
    assert cfg["environment"]["cameras"]["side"]["enabled"] is False


def test_training_resume_and_evaluation_outputs(tmp_path, capsys):
    config = load_policy_config()
    config['defaults'].update(epochs=1,minibatch_size=4)
    for policy in config['policies'].values():
        policy.update(actor_hidden_dims=[8],critic_hidden_dims=[8])
    policy_file = tmp_path/'policy.yaml'
    policy_file.write_text(yaml.safe_dump(config))
    cfg = load_run_config('chairman/train_ppo',[
        f'output_directory={tmp_path}',f'policy_config={policy_file}',
        'environment.backend=cpu','environment.num_envs=2',
        'training.iterations=1','training.rollout_steps=2','training.save_interval=1',
        'environment.stage_time_limits=[0.03,0.03,0.03,0.03,0.03,0.03]'])
    output = run_experiment(cfg,env_factory=factory)
    console = capsys.readouterr().out
    assert 'Rollout 1/1' in console and 'Policy' in console and 'Timeouts' in console
    assert 'Steps 4 | FPS' in console and '"env_steps"' not in console
    events = EventAccumulator(str(output / 'tensorboard')).Reload()
    assert events.Scalars('stages/stage_0/timeouts')[0].value == 2
    assert events.Scalars('policies/waist/policy_loss')[0].step == 4
    assert events.Scalars('performance/fps')[0].value > 0
    checkpoints = discover_checkpoints(output)
    assert [step for step,path in checkpoints]==[0,4]
    first = torch.load(checkpoints[0][1],weights_only=True)
    trained = torch.load(checkpoints[1][1],weights_only=True)
    assert trained['updates']==1 and trained['env_steps']==4
    assert any(not torch.equal(first['model'][key],value) for key,value in trained['model'].items())
    cfg['training']['checkpoint'] = str(checkpoints[1][1])
    cfg['training']['tensorboard'] = False
    resumed = run_experiment(cfg,env_factory=factory)
    assert not (resumed / 'tensorboard').exists()
    final = torch.load(discover_checkpoints(resumed)[-1][1],weights_only=True)
    assert final['updates']==2 and final['env_steps']==8
    evaluation = load_run_config('chairman/eval_ppo',[
        f'evaluation.model_directory={output}','environment.backend=cpu','environment.num_envs=2',
        'evaluation.episodes=2','evaluation.total_step_cap=2',
        'environment.stage_time_limits=[0.03,0.03,0.03,0.03,0.03,0.03]'])
    reports = run_experiment(evaluation,env_factory=factory)
    assert len(list(reports.glob('*.png')))==6
    import csv
    summaries = list(csv.DictReader((reports/'eval_ppo_summary.csv').open()))
    episodes = list(csv.DictReader((reports/'eval_ppo_episodes.csv').open()))
    assert len(summaries)==2 and len(episodes)==4
    assert [row['x_step'] for row in summaries]==['0','4']
    assert all(row['episode_length']=='2' for row in episodes)


def test_exact_terminal_chair_pose_and_each_world_counted_once():
    from test_chairman_task_hooks import initial_scene
    class Env:
        num_envs=2
        device=torch.device('cpu')
        scenario=SimpleNamespace(num_stages=2)
        def reset(self,**kwargs):
            self.state=initial_scene(2)
            self.state.assets['chair'].links.names=('base_link',)
            self.state.assets['chair'].links.position.zero_()
            self.t=0
            return torch.zeros(2,1), {'waist': torch.zeros(2)}
        def step(self,actions):
            self.t+=1
            terminal=deepcopy(self.state)
            terminal.assets['chair'].links.position[:,:,0]=self.t
            done=torch.tensor([True,self.t>=2])
            self.last_step_info=dict(done=done,task_success=torch.tensor([True,False]),reward_state=terminal)
            self.state=deepcopy(terminal)
            self.state.assets['chair'].links.position[done]=0 # emulate auto-reset
            return torch.zeros(2,1), {'waist': torch.tensor([1.,2.])}
    policy=SimpleNamespace(models={'waist':None},act=lambda obs,**kwargs:(torch.zeros(2,34),{}))
    settings=dict(episodes=2,total_step_cap=5,count_timeouts_as_failures=True,reward_aggregation='sum')
    summary,rows=evaluate_checkpoint(Env(),policy,settings,'checkpoint_10.pt',10)
    assert [r['episode_length'] for r in rows]==[1,2]
    assert [r['chair_displacement_xy'] for r in rows]==[1.,2.]
    assert [r['episode_reward'] for r in rows]==[1.,4.]
    assert summary['success_rate']==.5
    assert sum(summary[f'end_stage_{s}_count'] for s in range(2))==2
    settings['total_step_cap']=1
    summary,rows=evaluate_checkpoint(Env(),policy,settings,'checkpoint_10.pt',10)
    assert len(rows)==2 and rows[1]['capped']==1
    settings['count_timeouts_as_failures']=False
    summary,rows=evaluate_checkpoint(Env(),policy,settings,'checkpoint_10.pt',10)
    assert len(rows)==1 and rows[0]['success']==1


def test_robot_view_rotates_offsets_with_link():
    # Head turned 90 degrees around Z: its forward X becomes world Y.
    q=torch.tensor([[[2**-.5,0.,0.,2**-.5]]])
    links=LinkState(('head_link',),torch.tensor([[[2.,3.,4.]]]),q)
    state=SimpleNamespace(robot=SimpleNamespace(links=links))
    pos,look,up=robot_camera_pose(state,dict(link='head_link',position_offset=[1,0,0],look_at_offset=[2,0,0]))
    assert torch.allclose(pos,torch.tensor([2.,4.,4.]),atol=1e-6)
    assert torch.allclose(look,torch.tensor([2.,5.,4.]),atol=1e-6)
    assert torch.allclose(up,torch.tensor([0.,0.,1.]),atol=1e-6)


def test_real_training_evaluation_and_two_video_views(request,tmp_path):
    if not request.config.getoption('--run-genesis'):
        pytest.skip('Use --run-genesis for actual PPO updates, reports and both camera views')
    import subprocess
    small=load_policy_config()
    small['defaults'].update(epochs=1,minibatch_size=4)
    for part in small['policies'].values():
        part.update(actor_hidden_dims=[16],critic_hidden_dims=[16])
    policy_path=tmp_path/'policy.yaml'
    policy_path.write_text(yaml.safe_dump(small))
    stage_times='environment.stage_time_limits=[0.03,0.03,0.03,0.03,0.03,0.03]'
    cfg=load_run_config('chairman/train_ppo',[
        f'output_directory={tmp_path}',f'policy_config={policy_path}',
        'environment.num_envs=2','training.iterations=1','training.rollout_steps=2',
        'training.save_interval=1',stage_times])
    output=run_experiment(cfg)
    evaluation=load_run_config('chairman/eval_ppo',[
        f'evaluation.model_directory={output}','environment.num_envs=2',
        'evaluation.episodes=2','evaluation.total_step_cap=2',stage_times])
    reports=run_experiment(evaluation)
    assert len(list(reports.glob('*.png')))==6
    for view in ('third_person','robot'):
        video=load_run_config('chairman/eval_ppo_video',[
            f'evaluation.model_directory={output}','video.checkpoint=checkpoint_000000000004.pt',
            f'video.view={view}','video.seconds=0.06','video.width=64','video.height=64',stage_times])
        path=run_experiment(video)
        probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
                              '-show_entries','stream=width,height,nb_frames','-of','json',str(path)],
                             capture_output=True,text=True,check=True)
        stream=json.loads(probe.stdout)['streams'][0]
        assert (stream['width'],stream['height'])==(64,64)
        assert int(stream['nb_frames'])>=2
