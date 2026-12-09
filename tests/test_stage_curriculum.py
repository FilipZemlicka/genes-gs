from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from core import RobotConfig, Scenario
from task.chairman import checker as task_checker
from task.chairman.reset import init_stage0
from utils.checker import StageChecker, check
from utils.reset_curiculum import StageResetCurriculum
from test_chairman_task_hooks import initial_scene


class Sim:
    def __init__(self,state):
        self.state = deepcopy(state)
        self.reset_calls = []

    def get_state(self):
        return deepcopy(self.state)

    def set_stage(self,ids,stage):
        self.state.stage[ids] = stage
        self.state.stage_elapsed[ids] = 0

    def reset(self,scene,*,env_ids,return_state=True):
        self.reset_calls.append(env_ids.clone())
        for source,target in [(scene.robot,self.state.robot),
                              (scene.assets["chair"],self.state.assets["chair"])]:
            target.position[env_ids] = source.position[env_ids]
            target.quaternion[env_ids] = source.quaternion[env_ids]
            target.joints.position[env_ids] = source.joints.position[env_ids]
            target.linear_velocity[env_ids] = 0
            target.angular_velocity[env_ids] = 0
            target.joints.velocity[env_ids] = 0
        self.set_stage(env_ids,0)
        return self.get_state() if return_state else None


class Walker:
    def __init__(self,n):
        self.memory = torch.arange(n,device="cpu").float()+10

    def reset(self,ids):
        self.memory[ids] = 0


class Env:
    def __init__(self,scenario):
        self.scenario = scenario
        self.num_envs = scenario.num_envs
        self.device = torch.device("cpu")
        state = initial_scene(self.num_envs)
        state.robot.position[:,0] = torch.arange(self.num_envs,device="cpu").float()
        self.sim = Sim(state)
        self.state = self.sim.get_state()
        self.walker = Walker(self.num_envs)
        self.previous_action = torch.zeros(self.num_envs,34,device="cpu")
        self.last_joint_targets = self.state.robot.joints.position.clone()
        self.episode_steps = torch.zeros(self.num_envs,dtype=torch.long,device="cpu")
        self.initial_calls = 0
        def initial(source,out=None):
            self.initial_calls += 1
            return init_stage0(source,out=out)
        self.curriculum = StageResetCurriculum(scenario,self.state,reset_module=SimpleNamespace(init_stage0=initial))
        self.results = {}
        def function(sid):
            def evaluate(state,scenario):
                return self.results.get(sid,(torch.zeros(self.num_envs,dtype=torch.bool,device="cpu"),
                                             torch.zeros(self.num_envs,dtype=torch.bool,device="cpu")))
            return evaluate
        module = SimpleNamespace(**{f"check_stage{sid}":function(sid) for sid in range(scenario.num_stages)})
        self.checker = StageChecker(scenario,self.device,checker_module=module)
        self.last_step_info = {}

    def tick(self):
        self.sim.state.stage_elapsed += .02
        self.sim.state.step_count += 1
        self.episode_steps += 1
        self.state = self.sim.get_state()
        self.checker.invalidate()
        return check(self)

    def get_observations(self):
        return torch.cat((self.state.robot.position,self.state.stage[:,None].float()),-1)

    def reset_action_history(self, ids, joint_targets):
        self.previous_action[ids] = 0
        self.last_joint_targets[ids] = joint_targets

    def capture_snapshot(self,ids):
        return {"position":self.state.robot.position[ids].clone(),
                "velocity":self.state.robot.linear_velocity[ids].clone(),
                "memory":self.walker.memory[ids].clone(),
                "action":self.previous_action[ids].clone(),
                "targets":self.last_joint_targets[ids].clone()}

    def restore_snapshot(self,snapshot,ids,*,refresh_state=True):
        self.sim.state.robot.position[ids] = snapshot["position"]
        self.sim.state.robot.linear_velocity[ids] = snapshot["velocity"]
        self.walker.memory[ids] = snapshot["memory"]
        self.previous_action[ids] = snapshot["action"]
        self.last_joint_targets[ids] = snapshot["targets"]
        if refresh_state:
            self.state = self.sim.get_state()


def config(n=4,**kwargs):
    return Scenario(robot=RobotConfig(name="g1",file="unused.urdf"),num_envs=n,
                    stage_time_limits=(1.,1.,1.),**kwargs)


def masks(success,term):
    return torch.tensor(success,dtype=torch.bool,device="cpu"),torch.tensor(term,dtype=torch.bool,device="cpu")


def test_stage_time_limits_only_terminate_envs_in_the_relevant_stage():
    scene = initial_scene(4)
    scene.stage[:] = torch.tensor([0,1,2,1],device="cpu")
    scene.stage_elapsed[:] = torch.tensor([.10001,.20001,.5,.1],dtype=torch.float64,device="cpu")
    scenario = replace(config(),stage_time_limits=(.1,.2,1.))
    assert task_checker.check_stage0(scene,scenario)[1].tolist() == [True,False,False,False]
    assert task_checker.check_stage1(scene,scenario)[1].tolist() == [False,True,False,False]
    assert not task_checker.check_stage2(scene,scenario)[1].any()
    assert scenario.num_stages == 3
    with pytest.raises(ValueError,match="times"):
        replace(scenario,stage_time_limits=())


def test_mixed_stages_success_failure_final_completion_and_no_physical_reset_on_advance():
    env = Env(config(snapshot_probability=1.,stage0_reset_probability=1.))
    env.sim.state.stage[:] = torch.tensor([0,1,2,0],device="cpu")
    env.results[0] = masks([1,1,1,1],[0,0,0,0])
    env.results[1] = masks([1,1,1,1],[1,1,1,1])
    env.results[2] = masks([1,1,1,1],[0,0,0,0])
    success,term = env.tick()
    assert success.tolist() == [True,False,True,True]
    assert term.tolist() == [False,True,False,False]
    assert env.state.stage.tolist() == [1,0,0,1]
    assert env.curriculum.snapshot_counts == (0,2,0)
    assert len(env.sim.reset_calls) == 1 and env.sim.reset_calls[0].tolist() == [1,2]
    assert env.last_step_info["done"].tolist() == [False,True,True,False]
    assert env.last_step_info["reset_stage"].tolist() == [-1,0,0,-1]
    assert env.walker.memory[[0,3]].tolist() == [10,13]
    assert env.state.stage_elapsed.eq(0).all()


def test_timeouts_reset_only_expired_world_and_check_is_idempotent():
    env = Env(replace(config(n=2),stage_time_limits=(.02,.1,.1)))
    env.sim.state.stage[:] = torch.tensor([0,1],device="cpu")
    success,term = env.tick()
    assert not success.any() and term.tolist() == [True,False]
    assert env.sim.reset_calls[0].tolist() == [0]
    assert env.state.stage.tolist() == [0,1]
    assert env.state.stage_elapsed[1].item() == pytest.approx(.02)
    assert env.walker.memory.tolist() == [0,11]
    assert check(env)[1] is term and len(env.sim.reset_calls) == 1


def test_snapshot_reset_restores_momentum_and_walking_memory_without_stage0_init():
    env = Env(config(snapshot_probability=1.,stage0_reset_probability=0.))
    env.results[0] = masks([1,1,1,1],[0,0,0,0])
    env.tick()
    assert env.state.stage.eq(1).all()
    env.walker.memory.fill_(99)
    env.sim.state.robot.linear_velocity.fill_(99)
    env.results[1] = masks([0,0,0,0],[1,1,1,1])
    env.tick()
    assert env.initial_calls == 0 and env.sim.reset_calls == []
    assert env.state.stage.eq(1).all() and env.state.stage_elapsed.eq(0).all()
    assert env.state.robot.linear_velocity.eq(1).all()
    assert torch.equal(env.walker.memory,env.state.robot.position[:,0]+10)


def test_snapshot_probability_capacity_and_failure_priority():
    env = Env(config(snapshot_probability=0.,snapshot_capacity_per_stage=2,stage0_reset_probability=1.))
    env.results[0] = masks([1,1,1,1],[1,0,0,0])
    env.tick()
    assert env.curriculum.snapshot_counts == (0,0,0)
    assert env.state.stage.tolist() == [0,1,1,1]
    source = torch.arange(5,device="cpu")[:,None].float()
    env.curriculum.record(1,{"x":source})
    source.fill_(99)
    assert sorted(env.curriculum.banks[1]["x"].flatten().tolist()) == [3,4]
    env.curriculum.record(1,{"x":torch.tensor([[9.]],device="cpu")})
    assert env.curriculum.sizes[1] == 2
    assert sorted(env.curriculum.banks[1]["x"].flatten().tolist()) == [4,9]


def test_stage_count_is_configured_and_missing_checker_is_reported():
    scenario = replace(config(),stage_time_limits=(1.,)*8)
    assert scenario.num_stages == 8
    with pytest.raises(ValueError,match="check_stage6"):
        StageChecker(scenario,"cpu")


def test_one_stage_final_success_does_not_advance_out_of_bounds():
    env = Env(replace(config(n=2),stage_time_limits=(1.,)))
    env.results[0] = masks([1,1],[0,0])
    success,term = env.tick()
    assert success.all() and not term.any()
    assert env.last_step_info["task_success"].all() and env.last_step_info["done"].all()
    assert env.state.stage.eq(0).all() and env.initial_calls == 1
    assert env.curriculum.snapshot_counts == (0,)


def test_more_than_six_stages_and_disabled_curriculum():
    env = Env(replace(config(snapshot_probability=1.,stage0_reset_probability=0.),stage_time_limits=(1.,)*8))
    env.sim.state.stage[0] = 6
    env.results[6] = masks([1,0,0,0],[0,0,0,0])
    env.tick()
    assert env.state.stage[0] == 7 and env.curriculum.sizes[7] == 1
    env.results[7] = masks([0,0,0,0],[1,0,0,0])
    env.tick()
    assert env.state.stage[0] == 7 and env.initial_calls == 0
    disabled = Env(config(snapshot_probability=1.,reset_curriculum_enabled=False))
    disabled.results[0] = masks([1,1,1,1],[0,0,0,0])
    disabled.tick()
    assert disabled.state.stage.eq(1).all() and disabled.curriculum.snapshot_counts == (0,0,0)
    disabled.results[1] = masks([0,0,0,0],[1,1,1,1])
    disabled.tick()
    assert disabled.state.stage.eq(0).all() and disabled.initial_calls == 1


def test_real_genesis_curriculum_restores_velocities_and_gait_across_worlds(request,monkeypatch,tmp_path):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis for the actual snapshot continuation test")
    from main import make_scenario
    from env.chairman_env import ChairmanEnv
    scenario = replace(make_scenario(SimpleNamespace(
        free_base=True,num_envs=2,backend="cuda",seed=1,headless=True,
        video=None,width=32,height=32)),
        stage_time_limits=(.03,.03,.03),snapshot_probability=1.,
        snapshot_capacity_per_stage=2,stage0_reset_probability=0.,
        snapshot_directory=tmp_path,enable_disk_save=True,disk_save_probability=1.)
    def stage0(state,scenario):
        success = torch.zeros(2,dtype=torch.bool,device=state.stage.device)
        success[0] = state.step_count == 4
        return success,torch.zeros_like(success)
    def stage1(state,scenario):
        return torch.zeros(2,dtype=torch.bool,device=state.stage.device),torch.ones(2,dtype=torch.bool,device=state.stage.device)
    monkeypatch.setattr(task_checker,"check_stage0",stage0)
    monkeypatch.setattr(task_checker,"check_stage1",stage1)
    with ChairmanEnv(scenario) as env:
        env.reset(stage0_only=True)
        action = torch.zeros(2,34,device=env.device)
        action[:,31] = torch.tensor([.05,.1],device=env.device)
        env.step(action)
        source = env.state
        hidden = env.walker.hidden_state.clone()
        targets = env.last_joint_targets.clone()
        previous = env.previous_action.clone()
        assert env.state.stage.tolist() == [1,0]
        assert env.curriculum.snapshot_counts == (0,1,0)
        assert all(value.device.type == "cpu" for value in env.curriculum.banks[1].values())
        # Rebuild the RAM banks from disk, then restore this source into both GPU worlds.
        env.curriculum = StageResetCurriculum(replace(scenario,enable_disk_load=True),
                                             env.curriculum.initial_state)
        assert env.curriculum.snapshot_counts == (0,1,0)
        env.step(action)
        assert env.last_step_info["term"].tolist() == [True,True]
        assert env.last_step_info["timed_out"].tolist() == [False,True]
        assert env.state.stage.eq(1).all() and env.state.stage_elapsed.eq(0).all()
        for row in range(2):
            assert torch.allclose(env.state.robot.position[row],source.robot.position[0],atol=2e-5)
            assert torch.allclose(env.state.robot.quaternion[row],source.robot.quaternion[0],atol=2e-5)
            assert torch.allclose(env.state.robot.joints.position[row],source.robot.joints.position[0],atol=2e-5)
            assert torch.allclose(env.state.robot.joints.velocity[row],source.robot.joints.velocity[0],atol=2e-5)
            assert torch.allclose(env.state.robot.linear_velocity[row],source.robot.linear_velocity[0],atol=2e-5)
            assert torch.allclose(env.state.assets["chair"].joints.position[row],source.assets["chair"].joints.position[0],atol=2e-5)
            assert torch.equal(env.walker.hidden_state[:,row],hidden[:,0])
            assert torch.equal(env.last_joint_targets[row],targets[0])
            assert torch.equal(env.previous_action[row],previous[0])
        assert env.episode_steps.eq(0).all()
        env.reset(env_ids=[0],stage0_only=True)
        assert env.state.stage.tolist() == [0,1]
        assert env.walker.hidden_state[:,0].eq(0).all()


def test_disk_roundtrip_capacity_and_no_reexport(tmp_path):
    scenario = config(snapshot_capacity_per_stage=2, enable_disk_save=True,
                      enable_disk_load=True, disk_save_probability=1.,
                      snapshot_directory=tmp_path)
    env = Env(scenario)
    source = {"q": torch.arange(12, device="cpu").reshape(4, 3).float(),
              "hidden": torch.ones(4, 1, 8, device="cpu")}
    env.curriculum.record(1, source)
    paths = list(tmp_path.rglob("*.pt"))
    assert len(paths) == 1
    payload = torch.load(paths[0], map_location="cpu", weights_only=True)
    assert payload["tensors"]["q"].shape == (4, 3)
    source["q"].fill_(99)
    loaded = Env(replace(scenario, num_envs=2))
    assert loaded.curriculum.snapshot_counts == (0, 2, 0)
    assert torch.equal(loaded.curriculum.banks[1]["q"], payload["tensors"]["q"][-2:])
    assert all(value.device.type == "cpu" for value in loaded.curriculum.banks[1].values())
    assert len(list(tmp_path.rglob("*.pt"))) == 1
    sampled = loaded.curriculum.sample(1, 3)
    assert sampled["q"].shape == (3, 3) and sampled["q"].device == loaded.device
    assert not list(tmp_path.rglob("*.tmp"))


def test_disk_disabled_zero_probability_and_load_switch(tmp_path):
    env = Env(config(snapshot_directory=tmp_path / "disabled"))
    env.curriculum.record(1, {"x": torch.ones(2, 3, device="cpu")})
    assert not (tmp_path / "disabled").exists()
    env = Env(config(snapshot_directory=tmp_path / "zero", enable_disk_save=True,
                     disk_save_probability=0.))
    env.curriculum.record(1, {"x": torch.ones(2, 3, device="cpu")})
    assert env.curriculum.snapshot_counts == (0, 2, 0)
    assert not (tmp_path / "zero").exists()
    scenario = config(snapshot_directory=tmp_path / "saved", enable_disk_save=True,
                      disk_save_probability=1.)
    Env(scenario).curriculum.record(1, {"x": torch.ones(2, 3, device="cpu")})
    assert Env(scenario).curriculum.snapshot_counts == (0, 0, 0)  # load is off
    assert Env(replace(scenario, enable_disk_load=True)).curriculum.snapshot_counts == (0, 2, 0)


def test_disk_probability_is_per_snapshot_and_newest_files_fill_capacity(tmp_path, monkeypatch):
    scenario = config(snapshot_directory=tmp_path, enable_disk_save=True,
                      disk_save_probability=.5, snapshot_capacity_per_stage=3)
    env = Env(scenario)
    original_rand = torch.rand
    def predetermined(*args, **kwargs):
        if args == (4,):
            return torch.tensor([.1, .9, .2, .8], device="cpu")
        return original_rand(*args, **kwargs)
    monkeypatch.setattr(torch, "rand", predetermined)
    env.curriculum.record(1, {"x": torch.arange(4, device="cpu")[:, None]})
    first = next(tmp_path.rglob("*.pt"))
    assert torch.load(first, weights_only=True)["tensors"]["x"].flatten().tolist() == [0, 2]
    # Ensure deterministic ordering independent of filesystem timestamp resolution.
    import os
    os.utime(first, ns=(1, 1))
    env.curriculum.scenario = replace(scenario, disk_save_probability=1.)
    env.curriculum.record(1, {"x": torch.tensor([[10], [11]], device="cpu")})
    assert env.curriculum.recorded_counts == [0, 6, 0]
    assert env.curriculum.disk_saved_counts == [0, 4, 0]
    loaded = Env(replace(scenario, enable_disk_load=True))
    assert loaded.curriculum.snapshot_counts == (0, 3, 0)
    assert loaded.curriculum.disk_loaded_counts == [0, 3, 0]
    assert loaded.curriculum.disk_saved_counts == loaded.curriculum.recorded_counts == [0, 0, 0]
    assert sorted(loaded.curriculum.banks[1]["x"].flatten().tolist()) == [2, 10, 11]


def test_disk_rejects_incompatible_scene_and_schema(tmp_path):
    scenario = config(snapshot_directory=tmp_path, enable_disk_save=True,
                      disk_save_probability=1.)
    env = Env(scenario)
    env.curriculum.record(1, {"x": torch.ones(2, 3, device="cpu")})
    with pytest.raises(ValueError, match="Incompatible"):
        Env(replace(scenario, dt=.01, enable_disk_load=True))
    with pytest.raises(ValueError, match="schema"):
        env.curriculum.record(1, {"x": torch.ones(2, 4, device="cpu")})
    for overrides in ({"disk_save_probability": 1.1}, {"enable_disk_save": 1},
                      {"enable_disk_load": 1}, {"snapshot_directory": ""}):
        with pytest.raises(ValueError):
            replace(scenario, **overrides)
