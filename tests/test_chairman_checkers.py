from dataclasses import replace
import math
import pytest
import torch

from core import RobotConfig, Scenario
from task.chairman import checker as task
from utils.checker import StageChecker
from utils.checker_state import CheckerContext
from test_chairman_task_hooks import initial_scene


def valid_state(stage, n=3, device='cpu'):
    state=initial_scene(n,device)
    state.stage.fill_(stage)
    state.stage_elapsed.zero_()
    state.step_count=0
    state.simulation_time=0.
    robot,chair=state.robot.links,state.assets['chair'].links
    robot.linear_velocity.zero_()
    chair.linear_velocity.zero_()
    robot.angular_velocity.zero_()
    chair.angular_velocity.zero_()
    state.robot.joints.position.zero_()
    pos=task.TARGET_CHAIR_POSITION if stage>=3 else task.INITIAL_CHAIR_POSITION
    chair.position[:,chair.names.index('base_link')]=torch.tensor(pos,device=device)
    for ee,target,y in [('endeffector','target_hand_right',-.3),('left_endeffector','target_hand_left',.3)]:
        p=torch.tensor([pos[0],y,.8],device=device)
        chair.position[:,chair.names.index(target)]=p
        robot.position[:,robot.names.index(ee)]=p
    robot.position[:,robot.names.index('pelvis')]=torch.tensor([pos[0],.65,.8],device=device)
    robot.position[:,robot.names.index('left_shoulder_roll_link'),2]=1.2
    robot.position[:,robot.names.index('right_shoulder_roll_link'),2]=1.2
    robot.quaternion[:,robot.names.index('pelvis')]=torch.tensor([math.sqrt(.5),0,0,-math.sqrt(.5)],device=device)
    if stage in (2,3):
        for name,value in task.STAGE2_FINGER_JOINT_TARGETS.items():
            state.robot.joints.position[:,state.robot.joints.names.index(name)]=value
    return state


def tick(state,dt=.02):
    return replace(state,stage_elapsed=state.stage_elapsed+dt,step_count=state.step_count+4,
                   simulation_time=state.simulation_time+dt)


def run_steps(stage, state, count, context=None):
    context=context or CheckerContext(state.num_envs,state.robot.position.device)
    function=getattr(task,f'check_stage{stage}')
    results=[]
    for _ in range(count):
        state=tick(state)
        success,term=function(state,context=context)
        results.append((success,term))
    return state,context,results


@pytest.mark.parametrize('stage,steps',[(0,10),(1,3),(2,4),(3,10),(4,5),(5,5)])
def test_each_stage_requires_exact_consecutive_hold_and_success_is_not_failure(stage,steps):
    state,ctx,results=run_steps(stage,valid_state(stage),steps)
    assert all(not success.any() and not term.any() for success,term in results[:-1])
    assert results[-1][0].all() and not results[-1][1].any()
    assert not any(mask.any() for mask in ctx.failures.values())


def test_stage0_geometry_rotation_facing_and_vertical_velocity():
    state=valid_state(0)
    links=state.robot.links
    # Vertical pelvis oscillation must not block walking-stage completion.
    links.linear_velocity[:,links.names.index('pelvis'),2]=5.
    # Horizontal motion and facing away do block success in separate worlds.
    links.linear_velocity[1,links.names.index('pelvis'),0]=.21
    links.quaternion[2,links.names.index('pelvis')]=torch.tensor([math.sqrt(.5),0,0,math.sqrt(.5)])
    _,_,results=run_steps(0,state,10)
    assert results[-1][0].tolist()==[True,False,False]
    assert not results[-1][1].any()
    # Rotated chair: local +Y becomes -X; the robot must stand on that side.
    state=valid_state(0,n=1)
    chair,robot=state.assets['chair'].links,state.robot.links
    chair.quaternion[:,chair.names.index('base_link')]=torch.tensor([math.sqrt(.5),0,0,math.sqrt(.5)])
    robot.position[:,robot.names.index('pelvis')]=torch.tensor([.10,0,.8])
    robot.quaternion[:,robot.names.index('pelvis')]=torch.tensor([1.,0,0,0])
    assert run_steps(0,state,10)[2][-1][0].all()


def test_common_fall_chair_motion_and_strict_timeouts_only_affect_active_stage():
    state=valid_state(0)
    state.stage[:]=torch.tensor([0,0,1])
    for name in ('left_shoulder_roll_link','right_shoulder_roll_link'):
        state.robot.links.position[0,state.robot.links.names.index(name),2]=.399
    state.assets['chair'].links.position[1,0,0]+=.401
    success,term=task.check_stage0(state)
    assert term.tolist()==[True,True,False] and not success.any()
    state=valid_state(1,n=1)
    cfg=Scenario(robot=RobotConfig(name='g1',file='unused'),num_envs=1,
                 stage_time_limits=task.DEFAULT_STAGE_TIME_LIMITS)
    state.stage_elapsed.fill_(8.)
    assert not task.check_stage1(state,cfg)[1].any()
    state=replace(state,stage_elapsed=state.stage_elapsed+.02)
    assert task.check_stage1(state,cfg)[1].all()
    # The old chair-orientation dot product was computed but never used as failure.
    state=valid_state(1,n=1)
    state.assets['chair'].links.quaternion[:,0]=torch.tensor([0.,0,0,1.])
    assert not task.check_stage1(state)[1].any()


def test_stage1_speeds_orientation_sign_and_consecutive_stillness():
    state=valid_state(1)
    robot=state.robot.links
    robot.quaternion[0,robot.names.index('endeffector')]*=-1 # same orientation
    robot.linear_velocity[1,robot.names.index('left_endeffector'),0]=.31
    robot.position[2,robot.names.index('endeffector'),0]+=.051
    _,ctx,results=run_steps(1,state,3)
    assert results[-1][0].tolist()==[True,False,False]
    # A bad control step resets the hold; a repeated read does not increment it.
    state=valid_state(1,n=1)
    state,ctx,results=run_steps(1,state,2)
    task.check_stage1(state,context=ctx)
    assert ctx.counters['stage1_success'].item()==2
    state.robot.links.linear_velocity[:,state.robot.links.names.index('endeffector'),0]=.31
    state,ctx,results=run_steps(1,state,1,ctx)
    assert ctx.counters['stage1_success'].item()==0
    state.robot.links.linear_velocity.zero_()
    assert run_steps(1,state,3,ctx)[2][-1][0].all()


@pytest.mark.parametrize('stage', [2,3,4])
def test_hand_drift_is_recoverable_for_seven_control_steps_then_terminates(stage):
    state=valid_state(stage,n=1)
    state.robot.links.position[:,state.robot.links.names.index('endeffector'),0]+=.201
    state,ctx,results=run_steps(stage,state,8)
    assert all(not term.any() for _,term in results[:7])
    assert results[-1][1].all() and not results[-1][0].any()
    assert any(mask.all() for name,mask in ctx.failures.items() if 'drift' in name)
    # Returning within the recovery envelope clears the grace-period counter.
    state=valid_state(stage,n=1)
    state.robot.links.position[:,state.robot.links.names.index('endeffector'),0]+=.201
    state,ctx,_=run_steps(stage,state,7)
    state.robot.links.position[:,state.robot.links.names.index('endeffector'),0]-=.201
    state,ctx,_=run_steps(stage,state,1,ctx)
    state.robot.links.position[:,state.robot.links.names.index('endeffector'),0]+=.201
    assert not run_steps(stage,state,7,ctx)[2][-1][1].any()


def test_stage2_finger_targets_and_pose_constraints():
    state=valid_state(2)
    state.robot.joints.position[1,state.robot.joints.names.index('right_hand_index_0_joint')]+=.101
    state.robot.links.quaternion[2,state.robot.links.names.index('endeffector')]=torch.tensor([0.,0,0,1.])
    _,_,results=run_steps(2,state,4)
    assert results[-1][0].tolist()==[True,False,False]
    assert not results[-1][1].any() # neither orientation nor finger error alone resets
    state=valid_state(2,n=1)
    state.robot.joints.names=tuple('missing' if n=='right_hand_index_0_joint' else n for n in state.robot.joints.names)
    with pytest.raises(ValueError,match='missing joints'):
        task.check_stage2(state)


def test_stage3_requires_chair_in_goal_radius_and_stationary_but_allows_vertical_robot_motion():
    state=valid_state(3,n=4)
    chair=state.assets['chair'].links
    chair.position[1,0,0]=.15  # 0.40 m from the target
    chair.position[2,0,0]=.151
    chair.linear_velocity[3,0,2]=.201
    state.robot.links.linear_velocity[:,state.robot.links.names.index('pelvis'),2]=3.
    _,_,results=run_steps(3,state,10)
    assert results[-1][0].tolist()==[True,True,False,False]
    assert not results[-1][1].any()


@pytest.mark.parametrize('stage',[4,5])
def test_motion_grace_period_and_immediate_displacement_failure(stage):
    state=valid_state(stage,n=1)
    state.assets['chair'].links.linear_velocity[:,0,0]=.201
    _,_,results=run_steps(stage,state,10)
    assert all(not term.any() for _,term in results[:9])
    assert results[-1][1].all()
    state=valid_state(stage,n=1)
    state.assets['chair'].links.position[:,0,0]+=.401
    assert getattr(task,f'check_stage{stage}')(state)[1].all()


def test_stage4_does_not_require_closed_fingers_and_stage5_ignores_wrist_angles():
    state=valid_state(4,n=1)
    assert run_steps(4,state,5)[2][-1][0].all()
    state=valid_state(5,n=1)
    state.robot.joints.position[:,state.robot.joints.names.index('left_wrist_pitch_joint')]=1.
    assert run_steps(5,state,5)[2][-1][0].all()
    state=valid_state(5,n=1)
    state.robot.joints.position[:,state.robot.joints.names.index('left_elbow_joint')]=.351
    assert not run_steps(5,state,5)[2][-1][0].any()


def test_reset_same_stage_clears_only_selected_world_memory_and_contexts_are_independent():
    state=valid_state(0,n=2)
    state,ctx,_=run_steps(0,state,9)
    ctx.reset(torch.tensor([0]))
    state,ctx,results=run_steps(0,state,1,ctx)
    assert results[-1][0].tolist()==[False,True]
    other=CheckerContext(2,'cpu')
    assert not task.check_stage0(state,context=other)[0].any()
    assert ctx.counters['stage0_success'].tolist()==[1,10]
    # Stage change clears holds; returning to stage 0 cannot reuse the old nine ticks.
    state=replace(state,stage=torch.ones_like(state.stage),stage_elapsed=torch.zeros_like(state.stage_elapsed))
    task.check_stage1(tick(state),context=ctx)
    state=replace(state,stage=torch.zeros_like(state.stage),stage_elapsed=torch.zeros_like(state.stage_elapsed))
    assert not task.check_stage0(tick(state),context=ctx)[0].any()


def test_failure_wins_over_success_and_input_snapshot_is_not_mutated():
    state=valid_state(0,n=1)
    state,ctx,_=run_steps(0,state,9)
    state=tick(state)
    for name in ('left_shoulder_roll_link','right_shoulder_roll_link'):
        state.robot.links.position[:,state.robot.links.names.index(name),2]=.2
    before=state.robot.links.position.clone()
    success,term=task.check_stage0(state,context=ctx)
    assert not success.any() and term.all()
    assert torch.equal(before,state.robot.links.position)


def test_generic_orchestrator_advances_success_resets_failure_and_reports_reasons():
    from test_stage_curriculum import Env,config
    env=Env(config(n=2,snapshot_probability=1.,stage0_reset_probability=1.))
    env.sim.state=valid_state(0,n=2)
    env.state=env.sim.get_state()
    env.checker=StageChecker(env.scenario,env.device)
    for _ in range(9):
        success,term=env.tick()
        assert not success.any() and not term.any()
    for name in ('left_shoulder_roll_link','right_shoulder_roll_link'):
        env.sim.state.robot.links.position[0,env.sim.state.robot.links.names.index(name),2]=.2
    success,term=env.tick()
    assert success.tolist()==[False,True] and term.tolist()==[True,False]
    assert env.state.stage.tolist()==[0,1]
    assert env.last_step_info['failure_masks']['fall'].tolist()==[True,False]
    assert env.curriculum.snapshot_counts==(0,1,0)
    assert env.sim.reset_calls[0].tolist()==[0]
    assert env.checker.context.counters['stage0_success'][0]==0
    # Repeated public checks must neither advance nor increment hold counters twice.
    from utils.checker import check
    assert check(env)[0] is success
    assert env.state.stage.tolist()==[0,1]


def test_real_genesis_state_contains_all_checker_feedback(request):
    if not request.config.getoption('--run-genesis'):
        pytest.skip('Use --run-genesis to verify all six checkers against native G1/chair frames')
    from types import SimpleNamespace
    from main import make_scenario
    from env.chairman_env import ChairmanEnv
    scenario=make_scenario(SimpleNamespace(free_base=True,num_envs=2,backend='cuda',seed=1,
                                          headless=True,video=None,width=32,height=32))
    with ChairmanEnv(scenario) as env:
        env.reset(stage0_only=True)
        env.step(torch.zeros(2,34,device=env.device))
        state=env.state
        for sid in range(6):
            snapshot=replace(state,stage=torch.full_like(state.stage,sid),stage_elapsed=torch.zeros_like(state.stage_elapsed))
            ctx=task.create_checker_context(scenario,env.device)
            success,term=getattr(task,f'check_stage{sid}')(snapshot,scenario,context=ctx)
            assert success.shape==term.shape==(2,)
            assert success.dtype==term.dtype==torch.bool
            assert not task.check_termination(snapshot).any()


def test_physical_failure_at_timeout_does_not_bootstrap_as_a_pure_time_limit():
    from test_stage_curriculum import Env,config
    env=Env(replace(config(n=2,stage0_reset_probability=1.),stage_time_limits=(.019,1.,1.)))
    env.sim.state=valid_state(0,n=2)
    for name in ('left_shoulder_roll_link','right_shoulder_roll_link'):
        env.sim.state.robot.links.position[0,env.sim.state.robot.links.names.index(name),2]=.2
    env.state=env.sim.get_state()
    env.checker=StageChecker(env.scenario,env.device)
    env.tick()
    assert env.last_step_info['timed_out'].tolist()==[True,True]
    assert env.last_step_info['terminated'].tolist()==[True,False]
    assert env.last_step_info['truncated'].tolist()==[False,True]
