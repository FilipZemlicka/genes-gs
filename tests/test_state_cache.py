from types import SimpleNamespace
from unittest.mock import Mock
import torch

from core import CameraConfig
from utils.modules import integration


def simulation():
    Genesis = integration("genesis/genesis.py").Genesis
    sim = Genesis.__new__(Genesis)
    sim.device = torch.device("cpu")
    sim._closed = False
    sim._state_cache = None
    sim._camera_cache = {}
    sim.step_count = 0
    sim.stage = torch.zeros(1,dtype=torch.long,device="cpu")
    sim._stage_physics_steps = torch.zeros_like(sim.stage)
    sim._joint_targets = None
    sim._next_step_time = None
    sim.robot = object()
    sim.assets = {"chair":object()}
    camera = Mock()
    camera.get_pos.return_value = torch.zeros(3,device="cpu")
    camera.get_quat.return_value = torch.tensor([1.,0.,0.,0.],device="cpu")
    camera.get_lookat.return_value = torch.tensor([1.,0.,0.],device="cpu")
    camera.get_up.return_value = torch.tensor([0.,0.,1.],device="cpu")
    camera.render.return_value = (torch.ones(2,2,3,dtype=torch.uint8,device="cpu"),None,None,None)
    sim.cameras = {"camera":camera}
    sim.scenario = SimpleNamespace(
        num_envs=1,dt=.005,real_time=False,room=None,robot=object(),num_stages=6,
        assets=(SimpleNamespace(name="chair"),),cameras=(CameraConfig(name="camera",width=2,height=2),))
    sim.scene = SimpleNamespace(envs_offset=torch.zeros(1,3,device="cpu"),step=Mock(),reset=Mock())
    sim._entity_state = Mock(side_effect=lambda *args:object())
    return sim, camera


def test_repeated_reads_and_rgb_upgrade_do_not_reread_physics_or_rerender():
    sim,camera = simulation()
    first = sim.get_state()
    assert sim.get_state() is first
    assert sim._entity_state.call_count == 2  # robot and chair, once each
    assert first.cameras["camera"].rgb is None
    assert sim.get_state(render_cameras=True) is first
    assert first.cameras["camera"].rgb.shape == (2,2,3)
    sim.get_state(render_cameras=True)
    sim.get_camera_state("camera",render=True)
    assert sim._entity_state.call_count == 2
    assert camera.render.call_count == 1
    assert camera.get_pos.call_count == 1
    sim.robot = Mock()
    sim.joint_names, sim._joint_indices = ("hinge",), [0]
    sim.set_targets(torch.zeros(1,1,device="cpu"))
    assert sim.get_state() is first  # target updates alone do not move physics


def test_step_and_reset_invalidate_both_caches_and_keep_old_snapshots():
    sim,camera = simulation()
    first = sim.get_state(render_cameras=True)
    sim.step()
    assert sim._state_cache is None and sim._camera_cache == {}
    second = sim.get_state(render_cameras=True)
    assert second is not first and second.step_count == 1
    assert first.step_count == 0 and first.cameras["camera"].rgb is not None
    assert camera.render.call_count == 2
    sim._initial_state = first
    sim._prepare_reset = Mock(return_value=([],[]))
    reset = sim.reset()
    assert reset is not second and reset.step_count == 0
    assert reset.cameras["camera"].rgb is None
    assert sim.get_state() is reset
    sim.scene.reset.assert_called_once()


def test_camera_first_read_is_reused_and_manual_invalidation_refreshes():
    sim,camera = simulation()
    first_camera = sim.get_camera_state("camera",render=True)
    first = sim.get_state()
    assert first.cameras["camera"] is first_camera
    assert camera.get_pos.call_count == camera.render.call_count == 1
    sim.invalidate_state_cache()
    assert sim.get_state() is not first
    assert camera.get_pos.call_count == 2
