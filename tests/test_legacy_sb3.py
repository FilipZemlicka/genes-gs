"""Historical observation ABI, local action histories and safe SB3 inference."""
from copy import deepcopy
import io
import json
from pathlib import Path
import zipfile

import pytest
import torch

from core import ContactState, LinkState
from env.legacy_chairman_env import LegacyChairmanEnv
from policy.ppo.legacy_sb3 import NAMES, SB3ActorCritic, LegacySeparatePPO, discover_legacy_checkpoints
from policy.ppo.multi_ppo import ACTION_GROUPS, load_policy_config
from utils.config import read_yaml_config
from test_chairman_env import FakeSimulation, FakeWalker, scenario


def legacy_env(tmp_path):
    profile = read_yaml_config('chairman/policies/legacy_sb3')
    cursor,groups = 0,{}
    for name,width in profile['physical_groups'].items():
        groups[name] = list(range(cursor,cursor+width))
        cursor += width
    for name,parts in profile['composite_groups'].items():
        groups[name] = [i for key,start,end in parts for i in groups[key][start:end]]
    specs = {}
    for name in NAMES:
        part = 'walking' if name=='direction' else name
        physical = (['joint_positions','robot_body_states','pelvis_velocity'] if name=='waist' else
                    ['joint_positions','pelvis_velocity','chair_geometry','previous_walk_command','stage'] if name=='direction' else
                    ['joint_positions',name.split('_')[0]+'_hand_task','fingertip_forces','stage'] if 'fingers' in name else
                    ['joint_positions',name.split('_')[0]+'_hand_task','pelvis_velocity','chair_geometry','stage'])
        ids = [i for group in physical for i in groups[group]]
        actions = list(ACTION_GROUPS[part])
        if name=='direction':
            actions = ['walk_vx','walk_vy','walk_yaw_rate']
        specs[name] = dict(observation_groups=physical+['previous_policy_actions'],
                           observation_indices=ids,uses_action_history=True,action_names=actions,
                           observation_dim=len(ids)+2*len(actions),network_architecture=dict(pi=[8,5],vf=[7,4]))
    manifest = dict(format_version=1,policy_names=list(NAMES),policies=specs,global_timesteps=123)
    (tmp_path/'separate_policy_manifest.json').write_text(json.dumps(manifest))
    sim = FakeSimulation()
    for state in (sim.initial,sim.state):
        names = tuple(dict.fromkeys(tuple(profile['body_links'])+state.robot.links.names))
        state.robot.links = LinkState(names,torch.tensor([0.,0.,.8]).expand(2,len(names),3).clone(),
                                     torch.tensor([1.,0.,0.,0.]).expand(2,len(names),4).clone())
        for link in ('left_shoulder_roll_link','right_shoulder_roll_link'):
            state.robot.links.position[:,names.index(link),2] = 1.2
    env = LegacyChairmanEnv(scenario(),legacy_directory=tmp_path,simulation=sim,walker=FakeWalker())
    return env,manifest


def write_zip(path,model,step=123):
    path.parent.mkdir(parents=True,exist_ok=True)
    buffer = io.BytesIO()
    torch.save(model.state_dict(),buffer)
    arch = {name:[layer.out_features for layer in branch if isinstance(layer,torch.nn.Linear)]
            for name,branch in (('pi',model.mlp_extractor.policy_net),('vf',model.mlp_extractor.value_net))}
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('data',json.dumps(dict(policy_kwargs=dict(net_arch=arch),num_timesteps=step)))
        archive.writestr('policy.pth',buffer.getvalue())


def randomized_env(tmp_path):
    env,_ = legacy_env(tmp_path)
    generator = torch.Generator().manual_seed(712)
    def random(shape):
        return torch.randn(shape,generator=generator)
    for links in (env.state.robot.links,env.state.assets['chair'].links):
        links.position = random(links.position.shape)
        links.quaternion = torch.nn.functional.normalize(random(links.quaternion.shape),dim=-1)
        links.linear_velocity = random(links.position.shape)
        links.angular_velocity = random(links.position.shape)
    env.state.robot.joints.position = random((2,43))
    env.state.stage[:] = torch.tensor([2,5])
    env.previous_action.copy_(random((2,34)))
    env.state.robot.contacts = ContactState(
        torch.tensor([[10,11,10,30],[10,11,12,30]]),torch.tensor([[99,99,99,99],[99,99,99,99]]),
        torch.tensor([[[.6,.8,0],[0,3.,0],[.3,.4,0],[8.,0,0]],[[0,.2,0],[0,.6,0],[0,0,1.4],[8.,0,0]]]),
        torch.tensor([[True,True,True,True],[False,True,True,False]]),
        ('left_hand_thumb_2_link','right_hand_index_1_link','left_hand_middle_1_link','other'),
        (10,11,12,30),(99,))
    return env


def test_full_observation_matches_original_wrapper_reference(tmp_path):
    env = randomized_env(tmp_path)
    reference = json.loads((Path(__file__).parent/'fixtures/legacy_observation_reference.json').read_text())
    expected = torch.tensor(reference['observation'])
    torch.testing.assert_close(env.get_observations(),expected,rtol=1e-6,atol=1e-6)


def test_observation_semantics_and_local_history_reset(tmp_path):
    env,manifest = legacy_env(tmp_path)
    obs = env.reset()
    assert obs.shape==(2,328)
    assert {n:x.shape[1] for n,x in env.policy_observations(obs).items()} == dict(
        waist=279,right_arm=99,left_arm=99,right_fingers=80,left_fingers=80,direction=84)
    # Native joint order differs deliberately from typed state order.
    assert env.state.robot.joints.names!=env.legacy_joint_order
    for i,name in enumerate(env.legacy_joint_order):
        assert torch.equal(obs[:,i],env.state.robot.joints.position[:,env.state.robot.joints.names.index(name)])
    stage = env.legacy_observation_groups['stage']
    assert torch.equal(obs[:,stage],torch.tensor([[1.,0,0,0,0,0,0]]*2))
    before = deepcopy(env.action_history)
    env.policy_observations(obs); env.policy_observations(obs)
    assert all(torch.equal(before[n],env.action_history[n]) for n in NAMES)
    env.checker.limits.fill_(1000)
    action = env.action_space.sample(2)
    env.step(action)
    assert not env.last_step_info['done'].any()
    for name,ids in env.legacy_action_indices.items():
        assert torch.equal(env.action_history[name][:,0],action[:,ids])
        assert env.action_history[name][:,1].eq(0).all()
    env.step(action*.5)
    env.reset(env_ids=[1])
    for name,ids in env.legacy_action_indices.items():
        assert torch.equal(env.action_history[name][0,1],action[0,ids])
        assert env.action_history[name][1].eq(0).all()
    env.checker.limits.fill_(.001)
    env.step(action)
    assert env.last_step_info['done'].all()
    assert all(history.eq(0).all() for history in env.action_history.values())


def test_zip_weights_match_unscaled_sb3_actor_and_named_action_partition(tmp_path):
    env,manifest = legacy_env(tmp_path)
    for name,spec in manifest['policies'].items():
        model = SB3ActorCritic(spec)
        # Values outside physical limits must be CLIPPED, never tanh/rescaled.
        with torch.no_grad():
            model.action_net.weight.zero_()
            model.action_net.bias.fill_(10.)
        write_zip(tmp_path/name/'model_final.zip',model)
    policy = LegacySeparatePPO(env,tmp_path,load_policy_config())
    policy.load('model_final.zip')
    obs = env.reset()
    actions,_ = policy.act(obs,deterministic=True)
    assert torch.equal(actions,env.action_space.high.expand(2,-1))
    assert policy.env_steps==123
    assert discover_legacy_checkpoints(tmp_path)==[(123,Path('model_final.zip'))]
    (tmp_path/'waist/model_final.zip').unlink()
    with pytest.raises(ValueError,match='identical'):
        discover_legacy_checkpoints(tmp_path)


def test_manifest_layout_mismatch_is_rejected(tmp_path):
    env,manifest = legacy_env(tmp_path)
    manifest['policies']['waist']['observation_indices'].reverse()
    (tmp_path/'separate_policy_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='layout mismatch'):
        LegacyChairmanEnv(scenario(),legacy_directory=tmp_path,simulation=env.sim,walker=FakeWalker())


def test_legacy_configs_keep_native_training_separate():
    from utils.experiment import load_run_config
    assert load_run_config('chairman/eval_ppo_legacy')['checkpoint_format']=='sb3_separate'
    video = load_run_config('chairman/eval_ppo_video_legacy')
    assert video['environment']['num_envs']==1 and video['video']['checkpoint']=='model_final.zip'
    assert video['video']['stop_on_done'] is False
    assert video['environment']['dt']==.01
    assert video['environment']['decimation']==5
    assert 'checkpoint_format' not in load_run_config('chairman/train_ppo')
