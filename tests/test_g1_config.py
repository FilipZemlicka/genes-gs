from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest
import torch

from configs.g1 import G1_CONFIG, G1_JOINT_NAMES, LEG_JOINT_NAMES, make_g1_config
from core import RobotConfig
from utils.config import ROOT


def test_config_matches_model_resources_and_covers_all_scalar_joints():
    cfg = G1_CONFIG
    assert isinstance(cfg, RobotConfig)
    root = ET.parse(ROOT / cfg.urdf_file).getroot()
    model_joints = {joint.attrib['name'] for joint in root.findall('joint')
                    if joint.attrib['type'] in ('revolute', 'continuous', 'prismatic')}
    assert set(cfg.joint_names) == model_joints and len(cfg.joint_names) == 43
    assert set(cfg.link_names) == {link.attrib['name'] for link in root.findall('link')}
    assert cfg.base_link_name == 'pelvis'
    for field in ('kp', 'kd', 'force_limit', 'joint_lower_limits', 'joint_upper_limits'):
        assert set(getattr(cfg, field)) == model_joints
    assert len(cfg.initial_joint_positions) == 43
    assert (ROOT / cfg.gaussian_dir).is_dir()
    assert set(cfg.gaussian_files) <= set(cfg.link_names)
    assert all((ROOT / file).is_file() for file in cfg.gaussian_files.values())
    assert cfg.gaussian_files['left_ankle_pitch_link'].endswith('left_ankle_pitc_linkh.ply')


def test_old_actuator_gains_are_pd_gains_and_old_torque_limits_are_retained():
    cfg = G1_CONFIG
    assert cfg.kp['left_knee_joint'] == 150 and cfg.kd['left_knee_joint'] == 4
    assert cfg.force_limit['left_shoulder_yaw_joint'] == 25
    assert cfg.force_limit['right_elbow_joint'] == 25
    assert cfg.force_limit['left_hand_thumb_0_joint'] == 2.45
    assert cfg.force_limit['left_hand_index_1_joint'] == 1.4
    assert cfg.joint_upper_limits['right_hand_thumb_1_joint'] == .72431163
    assert cfg.stiffness is None and cfg.damping is None
    assert cfg.fixed is True and cfg.merge_fixed_links is False


def test_run_overrides_are_independent_and_keep_file_alias_consistent():
    first, second = make_g1_config(fixed=False), make_g1_config()
    first.kp['left_knee_joint'] = 50
    first.gaussian_files.clear()
    assert second.kp['left_knee_joint'] == G1_CONFIG.kp['left_knee_joint'] == 150
    assert second.gaussian_files and G1_CONFIG.gaussian_files
    assert first.fixed is False and second.fixed is True
    assert make_g1_config(urdf_file='other.urdf').file == 'other.urdf'
    assert make_g1_config(file='other.urdf').urdf_file == 'other.urdf'
    with pytest.raises(ValueError, match='same model'):
        make_g1_config(file='a.urdf', urdf_file='b.urdf')


def test_main_and_demo_use_the_shared_config_with_run_pose_overrides():
    from main import make_scenario
    from utils.modules import integration
    args = SimpleNamespace(free_base=True, video=False, num_envs=2, backend='cpu',
                           seed=1, headless=True, width=32, height=32)
    main_robot = make_scenario(args).robot
    demo_robot = integration('scripts/random_joint_demo.py').make_scenario(args).robot
    for cfg in (main_robot, demo_robot):
        assert cfg.kp == G1_CONFIG.kp and cfg.force_limit == G1_CONFIG.force_limit
        assert cfg.joint_lower_limits == G1_CONFIG.joint_lower_limits
        assert cfg.gaussian_files == G1_CONFIG.gaussian_files
        assert cfg.fixed is False
    args.robot_urdf = 'other.urdf'
    args.robot_position = (1., 2., 3.)
    custom = make_scenario(args).robot
    assert custom.file == custom.urdf_file == 'other.urdf'
    assert custom.pose.position == (1., 2., 3.)


def test_walking_reads_shared_joint_settings():
    from utils.walk import WalkingController
    walker = WalkingController(1, "cpu")
    torch.testing.assert_close(walker.lower, torch.tensor([G1_CONFIG.joint_lower_limits[n] for n in LEG_JOINT_NAMES]))
    torch.testing.assert_close(walker.upper, torch.tensor([G1_CONFIG.joint_upper_limits[n] for n in LEG_JOINT_NAMES]))


def test_robot_data_directory_has_no_python_programs():
    assert not list((ROOT / 'data/robot/g1').rglob('*.py'))
