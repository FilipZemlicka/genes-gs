from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from utils.gaussians import collect_upstream_g1_gaussians, apply_pose_driven_gaussian_links
from utils.urdf import read_joint_limits
from utils.walk import WalkingController
from test_chairman_env import robot_state


def test_walking_snapshot_restores_recurrent_state_for_next_prediction():
    walker = WalkingController(2, 'cpu')
    robot = robot_state()
    command = torch.tensor([[.1, 0., 0.], [0., .1, .2]])
    walker.walk(command, robot)
    snapshot = walker.capture_state([0, 1])
    expected = walker.walk(command, robot).clone()
    walker.walk(command, robot)
    walker.restore_state(snapshot, [0, 1])
    torch.testing.assert_close(walker.walk(command, robot), expected, atol=0., rtol=0.)
    walker.reset()
    assert walker.hidden_state.eq(0).all() and walker.cell_state.eq(0).all()
    assert walker.previous_action.eq(0).all() and walker.elapsed_time.eq(0).all()


def test_walk_reuses_joint_mapping_and_rejects_bad_input_before_advancing_memory():
    walker = WalkingController(2, 'cpu')
    robot = robot_state()
    command = torch.zeros(2, 3)
    walker.walk(command, robot)
    indices = walker._joint_indices[robot.joints.names]
    walker.walk(command, robot)
    assert walker._joint_indices[robot.joints.names] is indices
    elapsed = walker.elapsed_time.clone()
    with pytest.raises(ValueError, match='finite'):
        walker.walk(torch.full((2, 3), float('nan')), robot)
    torch.testing.assert_close(walker.elapsed_time, elapsed)


def test_urdf_limits_use_requested_order_and_support_other_robots(tmp_path):
    model = tmp_path / 'other.urdf'
    model.write_text('''<robot name="other">
      <joint name="first" type="revolute"><limit lower="-1" upper="2"/></joint>
      <joint name="second" type="prismatic"><limit lower="0" upper=".5"/></joint>
    </robot>''')
    assert read_joint_limits(model, ('second', 'first')) == ((0., -1.), (.5, 2.))
    with pytest.raises(ValueError, match='not found'):
        read_joint_limits(model, ('missing',))


def test_gaussian_mapping_preserves_aliases_and_multiple_objects_per_link(tmp_path):
    for name in ('head', 'torso_link', 'left_ankle_pitc_linkh', 'unrelated'):
        (tmp_path / f'{name}.ply').touch()
    objects, links = collect_upstream_g1_gaussians(
        None, tmp_path, ('torso_link', 'left_ankle_pitch_link'))
    assert set(objects) == {'head', 'torso_link', 'left_ankle_pitc_linkh'}
    assert links['head'] == links['torso_link'] == 'torso_link'
    assert links['left_ankle_pitc_linkh'] == 'left_ankle_pitch_link'
    renderer = SimpleNamespace(
        gaussian_start_indices={name: i * 10 for i, name in enumerate(objects)},
        gaussian_end_indices={name: (i + 1) * 10 for i, name in enumerate(objects)},
        set_objects_mapping=Mock(),
    )
    ordered = apply_pose_driven_gaussian_links(renderer, links)
    assert ordered == list(links.values())
    assert len(renderer.set_objects_mapping.call_args.args[0]) == 3
