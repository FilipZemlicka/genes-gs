from copy import deepcopy
from dataclasses import replace
import pytest
import torch

from core import AssetState, JointState, LinkState, RobotConfig, RobotState, Scenario, SceneState
from configs.g1 import G1_JOINT_NAMES, LEG_DEFAULTS, LEG_JOINT_NAMES, UPPER_JOINT_NAMES
from env.chairman_env import ChairmanEnv
from utils.walk import WalkingController


def robot_state(names=G1_JOINT_NAMES, n=2):
    default = dict(zip(G1_JOINT_NAMES, LEG_DEFAULTS+(0.,)*31))
    q = torch.tensor([[default[name] for name in names]]*n, device="cpu")
    position = torch.tensor([[0.,0.,0.8]]*n, device="cpu")
    quaternion = torch.tensor([[1.,0.,0.,0.]]*n, device="cpu")
    link_names = ("right_hand_palm_link", "pelvis", "left_shoulder_roll_link",
                  "right_shoulder_roll_link", "endeffector", "left_endeffector", "torso_link", "head_link")
    link_pos = position[:,None].expand(n,len(link_names),3).clone()
    link_pos[:,0] += position.new_tensor([.3,-.2,.2])
    link_pos[:,2:4,2] = 1.2
    return RobotState(
        name="g1", position=position, quaternion=quaternion,
        linear_velocity=torch.zeros(n,3,device="cpu"), angular_velocity=torch.zeros(n,3,device="cpu"),
        joints=JointState(names, q, torch.zeros_like(q)),
        links=LinkState(link_names, link_pos, quaternion[:,None].expand(n,len(link_names),4).clone()),
    )


def scenario(n=2):
    return Scenario(robot=RobotConfig(name="g1", file="data/robot/g1/urdf/g1_mygym.urdf"), num_envs=n)


class FakeSimulation:
    def __init__(self):
        self.device = torch.device("cpu")
        self.steps = 0
        self.dt = .005
        self.targets = None
        robot = robot_state(tuple(reversed(G1_JOINT_NAMES)))
        chair = AssetState(
            name="chair", position=torch.full((2,3),100.,device="cpu"), quaternion=robot.quaternion.clone(),
            linear_velocity=torch.zeros(2,3,device="cpu"), angular_velocity=torch.zeros(2,3,device="cpu"),
            joints=JointState((),torch.empty(2,0,device="cpu"),torch.empty(2,0,device="cpu")),
            links=LinkState(("base_link","target_hand_right","target_hand_left"),
                            torch.tensor([[[1.,0.,.03],[1.,-.3,.8],[1.,.3,.8]]]*2,device="cpu"),
                            robot.quaternion[:,None].expand(2,3,4).clone()),
        )
        self.initial = SceneState(robot, {"chair":chair}, {}, None, 2,
                                  torch.zeros(2,3,device="cpu"),0,0.)
        self.state = deepcopy(self.initial)

    def get_state(self, **kwargs):
        state = deepcopy(self.state)
        if kwargs.get("include_link_inertials"):
            links = state.robot.links
            links.center_of_mass = links.position.clone()
            links.mass = torch.ones(state.num_envs, len(links.names), device=self.device)
            links.parent_names = tuple(None if name == "pelvis" else
                                       "pelvis" if name == "torso_link" else "torso_link"
                                       for name in links.names)
        return state

    def set_targets(self, targets):
        self.targets = targets.clone()

    def step(self):
        self.steps += 1
        self.state.robot.joints.position.copy_(self.targets)
        self.state.step_count += 1
        self.state.simulation_time += self.dt
        self.state.stage_elapsed += self.dt

    def reset(self, scene=None, env_ids=None, return_state=True):
        source = self.initial if scene is None else scene
        ids = torch.arange(2,device="cpu") if env_ids is None else torch.as_tensor(env_ids,device="cpu")
        self.state.robot.joints.position[ids] = source.robot.joints.position[ids]
        self.set_stage(ids,0)
        return self.get_state() if return_state else None

    def set_stage(self, ids, stage):
        self.state.stage[ids] = stage
        self.state.stage_elapsed[ids] = 0


class FakeWalker:
    max_command = torch.tensor([.8,.5,1.57],device="cpu")

    def __init__(self):
        self.calls = []
        self.reset_ids = None

    def walk(self, command, robot):
        self.calls.append(command.clone())
        return torch.arange(12,device="cpu").float()[None].expand(len(command),-1)/100

    def reset(self, ids):
        self.reset_ids = ids.clone()


def test_sensor_noise_leaves_state_clean_and_action_noise_goes_through_limits(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    sim, walker = FakeSimulation(), FakeWalker()
    env = ChairmanEnv(scenario(), simulation=sim, walker=walker, action_rate_limits=[4., 1.5, 1.5, 3.],
                      observation_noise={"scale": 1, "std": {"joint_position": .01}},
                      action_noise={"scale": 1, "std": {"vx": 2.}})
    obs, _ = env.reset()
    joint = env.observation_slices["joint_position"]
    history = env.observation_slices["previous_action"]
    torch.testing.assert_close(obs[:, joint], env.state.robot.joints.position[:, env._g1_indices] + .01)
    torch.testing.assert_close(env.state.robot.joints.position, sim.initial.robot.joints.position)
    torch.testing.assert_close(obs[:, history], env.previous_action)

    action = env.previous_action.clone()
    for _ in range(2):
        obs, _ = env.step(action)
    torch.testing.assert_close(walker.calls[0][:, 0], torch.full((2,), .03))
    torch.testing.assert_close(walker.calls[1][:, 0], torch.full((2,), .06))
    torch.testing.assert_close(action[:, -3:], torch.zeros(2, 3))
    torch.testing.assert_close(obs[:, history], env.previous_action)


def test_action_rate_limits_start_from_each_reset_pose_and_apply_to_walking_commands():
    sim, walker = FakeSimulation(), FakeWalker()
    env = ChairmanEnv(scenario(), simulation=sim, walker=walker,
                      action_rate_limits=[4., 1.5, 1.5, 3.])
    scene = sim.get_state()
    waist = "waist_yaw_joint"
    joint_index = scene.robot.joints.names.index(waist)
    action_index = env.action_names.index(waist)
    scene.robot.joints.position[:, joint_index] = torch.tensor([.6, -.4])
    obs, _ = env.reset(scene=scene)
    torch.testing.assert_close(obs[:, env.observation_slices["previous_action"]][:, action_index],
                               torch.tensor([.6, -.4]))
    action = env.action_space.high.expand(2, -1).clone()
    action[1] = env.action_space.low
    env.step(action)
    torch.testing.assert_close(walker.calls[-1], torch.tensor([[.03, .03, .06], [-.03, -.03, -.06]]))
    torch.testing.assert_close(sim.targets[:, joint_index], torch.tensor([.68, -.48]))
    torch.testing.assert_close(sim.targets[:, env._leg_indices],
                               torch.arange(12).float().expand(2, -1) / 100)
    torch.testing.assert_close(env.last_step_info["actions"], env.previous_action)

    env.reset(scene=scene, env_ids=[0])
    env.step(action)
    torch.testing.assert_close(walker.calls[-1], torch.tensor([[.03, .03, .06], [-.06, -.06, -.12]]))
    torch.testing.assert_close(sim.targets[:, joint_index], torch.tensor([.68, -.56]))


def test_env_contract_action_mapping_substeps_and_moving_chair_observation():
    sim, walker = FakeSimulation(), FakeWalker()
    env = ChairmanEnv(scenario(), simulation=sim, walker=walker)
    obs, _ = env.reset()
    assert isinstance(obs,torch.Tensor) and obs.shape == (2,138)
    assert env.observation_space.shape == (138,)
    assert env.action_space.shape == (34,)
    assert env.action_names == UPPER_JOINT_NAMES+("vx","vy","yaw_rate")
    # Observe the movable link, not the deliberately distant chair anchor.
    assert torch.allclose(obs[:,env.observation_slices["chair_position"]],
                          torch.tensor([[1.,0.,-.77]]*2,device="cpu"))
    actions = torch.zeros(2,34,device="cpu")
    actions[:,:31] = 100  # clipping must apply before targets reach Genesis
    actions[:,-3:] = torch.tensor([.2,-.1,.3],device="cpu")
    obs, _ = env.step(actions)
    assert obs.shape == (2,138) and sim.steps == 4
    assert len(walker.calls) == 1
    assert torch.equal(walker.calls[0], actions[:,-3:])
    index = {name:i for i,name in enumerate(env.state.robot.joints.names)}
    for i,name in enumerate(UPPER_JOINT_NAMES):
        assert torch.equal(sim.targets[:,index[name]],env.action_space.high[i].expand(2))
    for i,name in enumerate(LEG_JOINT_NAMES):
        assert torch.allclose(sim.targets[:,index[name]],torch.full((2,),i/100,device="cpu"))
    assert env.episode_steps.tolist() == [1,1]
    history = env.previous_action.clone()
    reset_obs, _ = env.reset(env_ids=[1])
    assert reset_obs.shape == obs.shape
    assert torch.equal(env.previous_action[0],history[0])
    assert env.previous_action[1].eq(0).all()
    assert walker.reset_ids.tolist() == [1]
    assert env.episode_steps.tolist() == [1,0]


def test_configured_joint_limits_reach_action_space_in_g1_order():
    cfg = scenario()
    # The simulation returns reversed joint order; vectors belong to config order.
    lower = tuple(-1. - i / 100 for i in range(43))
    upper = tuple(1. + i / 100 for i in range(43))
    cfg = replace(cfg, robot=replace(cfg.robot, joint_names=G1_JOINT_NAMES,
                                   joint_lower_limits=lower, joint_upper_limits=upper))
    env = ChairmanEnv(cfg, simulation=FakeSimulation(), walker=FakeWalker())
    torch.testing.assert_close(env.action_space.low[:31], torch.tensor(lower[12:]))
    torch.testing.assert_close(env.action_space.high[:31], torch.tensor(upper[12:]))


def test_custom_observation_layout_and_invalid_actions_do_not_advance_physics():
    sim = FakeSimulation()
    env = ChairmanEnv(scenario(), simulation=sim, walker=FakeWalker(),
                      observation_fields=("joint_position","previous_action"))
    assert env.reset()[0].shape == (2,77)
    with pytest.raises(ValueError,match="shape"):
        env.step(torch.zeros(2,43,device="cpu"))
    with pytest.raises(ValueError,match="finite"):
        env.step(torch.full((2,34),float("nan"),device="cpu"))
    assert sim.steps == 0
    sample = env.action_space.sample(2)
    assert sample.shape == (2,34)
    assert (sample>=env.action_space.low).all() and (sample<=env.action_space.high).all()


def test_real_motion_model_output_joint_order_and_selective_memory_reset():
    robot = robot_state()
    walker = WalkingController(2,"cpu")
    command = torch.tensor([[.1,0.,0.],[0.,.1,.2]],device="cpu")
    first = walker.walk(command,robot)
    assert first.shape == (2,12) and torch.isfinite(first).all()
    assert (first>=walker.lower).all() and (first<=walker.upper).all()
    reordered = robot_state(tuple(reversed(G1_JOINT_NAMES)))
    other = WalkingController(2,"cpu")
    assert torch.allclose(first,other.walk(command,reordered),atol=1e-6)
    walker.walk(command,robot)
    memory = walker.hidden_state.clone()
    walker.reset([0])
    assert walker.hidden_state[:,0].eq(0).all()
    assert torch.equal(walker.hidden_state[:,1],memory[:,1])
    assert torch.allclose(walker.walk(command,robot)[0],first[0],atol=1e-6)
    with pytest.raises(ValueError,match="50 Hz"):
        WalkingController(2,"cpu",control_dt=.01)


def test_legacy_20hz_advances_five_physics_steps_and_gait_by_50ms():
    from dataclasses import replace
    sim = FakeSimulation()
    sim.dt = .01
    walker = WalkingController(2,"cpu",control_dt=.05)
    env = ChairmanEnv(replace(scenario(),dt=.01),decimation=5,simulation=sim,walker=walker)
    env.reset()
    action = torch.zeros(2,34)
    action[:,-3] = .1
    for _ in range(3):
        env.step(action)
    assert env.control_dt == .05
    assert sim.steps == 15
    assert env.state.simulation_time == pytest.approx(.15)
    torch.testing.assert_close(env.state.stage_elapsed,torch.full_like(env.state.stage_elapsed,.15))
    torch.testing.assert_close(walker.elapsed_time,torch.full((2,),.15))
    assert env.episode_steps.tolist()==[3,3]
    memory = walker.hidden_state.clone()
    env.reset(env_ids=[1])
    assert walker.elapsed_time[1]==0
    assert walker.elapsed_time[0]==pytest.approx(.15)
    assert torch.equal(walker.hidden_state[:,0],memory[:,0])


def test_chairman_env_with_real_genesis_and_walking_memory(request):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis for the physical ChairmanEnv test")
    from types import SimpleNamespace
    from main import make_scenario
    cfg = make_scenario(SimpleNamespace(
        free_base=True, num_envs=2, backend="cuda", seed=1,
        headless=True, video=None, width=32, height=32))
    with ChairmanEnv(cfg) as env:
        obs, _ = env.reset()
        assert obs.shape == (2,138)
        action = torch.zeros(2,34,device=env.device)
        action[:,31] = .1
        for _ in range(5):
            obs, _ = env.step(action)
            assert torch.isfinite(obs).all()
        assert env.sim.step_count == 20
        assert env.episode_steps.tolist() == [5,5]
        memory = env.walker.hidden_state.clone()
        assert memory.abs().max() > 0
        scene = env.get_state()
        scene.robot.position[1,2] = .9
        scene.assets["chair"].position[1,0] = 1.2
        obs, _ = env.reset(scene,env_ids=[1])
        assert obs.shape == (2,138)
        assert torch.equal(env.walker.hidden_state[:,0],memory[:,0])
        assert env.walker.hidden_state[:,1].eq(0).all()
        assert env.episode_steps.tolist() == [5,0]
        assert env.previous_action[1].eq(0).all()
        assert env.state.robot.position[1,2].item() == pytest.approx(.9)
        assert env.state.assets["chair"].position[1,0].item() == pytest.approx(1.2)
        assert torch.isfinite(env.step(action)[0]).all()


def test_reset_and_step_return_rewards_owned_by_environment():
    env = ChairmanEnv(scenario(), simulation=FakeSimulation(), walker=FakeWalker())
    obs, rewards = env.reset()
    assert obs.shape == (2, env.num_observations)
    assert set(rewards) == {'waist', 'right_arm', 'left_arm', 'right_fingers', 'left_fingers', 'walking'}
    assert all(value.shape == (2,) and value.device == env.device and value.eq(0).all()
               for value in rewards.values())
    obs, rewards = env.step(torch.zeros(2, 34))
    assert rewards is env.rewards
    assert env.reward_manager(env) is rewards
    assert all(torch.isfinite(value).all() for value in rewards.values())
    assert env.reward_manager.last_components
    reset_obs, zero_rewards = env.reset(env_ids=[0])
    assert reset_obs.shape == obs.shape
    assert all(value.eq(0).all() for value in zero_rewards.values())
    assert env.last_step_info == {}
    # Empty reset selections also work with existing reward histories.
    env.reset(env_ids=[])
