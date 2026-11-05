import pytest
import torch

from core import AssetConfig, JointState, LinkState, Pose, RobotConfig, RoomConfig, Scenario
from utils.modules import integration


def test_link_state_packed_layout_and_static_defaults():
    p = torch.arange(18,dtype=torch.float32,device="cpu").reshape(2,3,3)
    q = torch.arange(24,dtype=torch.float32,device="cpu").reshape(2,3,4)
    v, w = p+100, p+200
    links = LinkState(("a","b","c"),p,q,v,w)
    packed = links.as_tensor()
    assert packed.shape == (2,3,13)
    assert torch.equal(packed[...,:3],p)
    assert torch.equal(packed[...,3:7],q)
    assert torch.equal(packed[...,7:10],v)
    assert torch.equal(packed[...,10:13],w)
    static = LinkState(links.names,p,q)
    assert static.linear_velocity.eq(0).all() and static.angular_velocity.eq(0).all()


def test_joint_feedback_uses_child_link_frames_in_joint_order():
    links = LinkState(("base","arm","tip"),
                      torch.arange(18,dtype=torch.float32,device="cpu").reshape(2,3,3),
                      torch.arange(24,dtype=torch.float32,device="cpu").reshape(2,3,4))
    joints = JointState(("tip_joint","arm_joint"),torch.zeros(2,2,device="cpu"),
                        torch.ones(2,2,device="cpu"),
                        child_link_names=("tip","arm"),
                        _child_link_indices=torch.tensor([2,1],device="cpu"),_links=links)
    spatial = joints.child_links
    assert spatial.names == ("tip","arm")
    assert torch.equal(spatial.position[:,0],links.position[:,2])
    assert torch.equal(spatial.quaternion[:,1],links.quaternion[:,1])
    assert spatial.as_tensor().shape == (2,2,13)


def test_live_robot_asset_and_room_link_velocities(request,tmp_path):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis for actual spatial feedback")
    model = tmp_path/"rotating_arm.urdf"
    model.write_text('''<robot name="rotating_arm">
      <link name="base"><inertial><origin xyz="0 0 0"/><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>
      <link name="arm"><inertial><origin xyz="0 0 .2"/><mass value="1"/><inertia ixx=".02" iyy=".02" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>
      <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="10"/></joint>
      <link name="tip"><inertial><origin xyz="0 0 0"/><mass value=".1"/><inertia ixx=".001" iyy=".001" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial></link>
      <joint name="tip_joint" type="fixed"><parent link="arm"/><child link="tip"/><origin xyz="0 0 .4"/></joint>
    </robot>''')
    scenario = Scenario(
        robot=RobotConfig(name="robot",file=model,fixed=True,joint_names=("hinge",),kp=0.,kd=0.),
        assets=(AssetConfig(name="chair",file=model,fixed=True,pose=Pose(position=(2.,0.,0.))),),
        room=RoomConfig(file=model,morph="urdf",pose=Pose(position=(-2.,0.,0.))),
        backend="cuda",num_envs=2,gravity=(0.,0.,0.),ground=False,collision=False,
    )
    Genesis = integration("genesis/genesis.py").Genesis
    with Genesis(scenario) as sim:
        robot_dof = sim.robot.get_joint("hinge").dofs_idx_local
        asset = sim.assets["chair"]
        asset_dof = asset.get_joint("hinge").dofs_idx_local
        sim.robot.set_dofs_velocity(torch.tensor([[.5],[1.]],device=sim.device),robot_dof)
        asset.set_dofs_velocity(torch.tensor([[-.25],[-.75]],device=sim.device),asset_dof)
        before = sim.get_state()
        sim.step()
        after = sim.get_state()
        for entity,state,old in ((sim.robot,after.robot,before.robot),
                                 (asset,after.assets["chair"],before.assets["chair"])):
            links = state.links
            assert links.position.shape == links.linear_velocity.shape == links.angular_velocity.shape == (2,3,3)
            assert links.quaternion.shape == (2,3,4)
            assert torch.isfinite(links.as_tensor()).all()
            assert links.linear_velocity.abs().max() > .01
            assert links.angular_velocity.abs().max() > .01
            assert torch.allclose(links.angular_velocity,entity.get_links_ang())
            # Independent numerical derivative at the moving tip checks that
            # velocity is exported at the same physical origin as position.
            tip = links.names.index("tip")
            derivative = (links.position[:,tip]-old.links.position[:,tip])/scenario.dt
            assert torch.allclose(derivative,links.linear_velocity[:,tip],atol=.005,rtol=.02)
            bodies = state.joints.child_links
            assert bodies.names == ("arm",)
            arm = links.names.index("arm")
            assert torch.allclose(bodies.quaternion[:,0],links.quaternion[:,arm])
            assert torch.allclose(bodies.angular_velocity[:,0],links.angular_velocity[:,arm])
            assert state.joints.position.shape == state.joints.velocity.shape == (2,1)
            assert torch.allclose(state.joints.velocity,entity.get_dofs_velocity(entity.get_joint("hinge").dofs_idx_local))
        assert after.room.geometry.links.as_tensor().shape == (2,3,13)
        assert after.room.geometry.links.linear_velocity.eq(0).all()
        saved = after.robot.links.linear_velocity.clone()
        sim.step()
        assert torch.equal(saved,after.robot.links.linear_velocity)
