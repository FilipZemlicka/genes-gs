"""Single source of G1 model resources and physical joint settings.

Joint rows are (kp, kd, torque_limit, lower_limit, upper_limit, initial_position).
The old actuator stiffness/damping are PD gains here, not passive joint springs.
Scene-wide collision switches and gravity remain in Scenario. USD/MJCF and
other-engine settings from the old config are not used by the Genesis URDF loader.
"""
from copy import deepcopy
from dataclasses import replace

from core import Pose, RobotConfig


# Ordering is part of the walking/PPO interface: 12 leg joints, then 31 upper joints.
# name:                             kp, kd, torque [N m], lower/upper/initial [rad]
JOINTS = {
    'left_hip_pitch_joint': (100, 2, 88, -2.5307, 2.8798, -0.1),
    'left_hip_roll_joint': (100, 2, 139, -0.5236, 2.9671, 0.0),
    'left_hip_yaw_joint': (100, 2, 88, -2.7576, 2.7576, 0.0),
    'left_knee_joint': (150, 4, 139, -0.087267, 2.8798, 0.3),
    'left_ankle_pitch_joint': (40, 2, 50, -0.87267, 0.5236, -0.2),
    'left_ankle_roll_joint': (40, 2, 50, -0.2618, 0.2618, 0.0),
    'right_hip_pitch_joint': (100, 2, 88, -2.5307, 2.8798, -0.1),
    'right_hip_roll_joint': (100, 2, 139, -2.9671, 0.5236, 0.0),
    'right_hip_yaw_joint': (100, 2, 88, -2.7576, 2.7576, 0.0),
    'right_knee_joint': (150, 4, 139, -0.087267, 2.8798, 0.3),
    'right_ankle_pitch_joint': (40, 2, 50, -0.87267, 0.5236, -0.2),
    'right_ankle_roll_joint': (40, 2, 50, -0.2618, 0.2618, 0.0),
    #waist
    
    'waist_yaw_joint': (300, 3, 88, -2.618, 2.618, 0.0),
    'waist_roll_joint': (300, 3, 88, -0.52, 0.52, 0.0),
    'waist_pitch_joint': (300, 3, 88, -0.52, 0.52, 0.0),
    #left arm
    'left_shoulder_pitch_joint': (100, 2, 25, -3.0892, 2.6704, 0.0),
    'left_shoulder_roll_joint': (100, 2, 25, -1.5882, 2.2515, 0.0),
    'left_shoulder_yaw_joint': (50, 2, 25, -2.618, 2.618, 0.0),
    'left_elbow_joint': (50, 2, 25, -1.0472, 2.0944, 0.0),
    'left_wrist_roll_joint': (20, 1, 20, -1.972222054, 1.972222054, 0.0),
    'left_wrist_pitch_joint': (20, 1, 20, -1.614429558, 1.614429558, 0.0),
    'left_wrist_yaw_joint': (20, 1, 20, -1.614429558, 1.614429558, 0.0),
    #left hand
    'left_hand_thumb_0_joint': (5, 0.5, 2.45, -1.04719755, 1.04719755, 0.0),
    'left_hand_thumb_1_joint': (5, 0.5, 1.4, -0.72431163, 1.04719755, 0.0),
    'left_hand_thumb_2_joint': (5, 0.5, 1.4, 0.0, 1.74532925, 0.0),
    'left_hand_middle_0_joint': (5, 0.5, 1.4, -1.57079632, 0.0, 0.0),
    'left_hand_middle_1_joint': (5, 0.5, 1.4, -1.74532925, 0.0, 0.0),
    'left_hand_index_0_joint': (5, 0.5, 1.4, -1.57079632, 0.0, 0.0),
    'left_hand_index_1_joint': (5, 0.5, 1.4, -1.74532925, 0.0, 0.0),
    #right arm
    'right_shoulder_pitch_joint': (100, 2, 25, -3.0892, 2.6704, 0.0),
    'right_shoulder_roll_joint': (100, 2, 25, -2.2515, 1.5882, 0.0),
    'right_shoulder_yaw_joint': (50, 2, 25, -2.618, 2.618, 0.0),
    'right_elbow_joint': (50, 2, 25, -1.0472, 2.0944, 0.0),
    'right_wrist_roll_joint': (20, 1, 20, -1.972222054, 1.972222054, 0.0),
    'right_wrist_pitch_joint': (20, 1, 20, -1.614429558, 1.614429558, 0.0),
    'right_wrist_yaw_joint': (20, 1, 20, -1.614429558, 1.614429558, 0.0),
    #right hand
    'right_hand_thumb_0_joint': (5, 0.5, 2.45, -1.04719755, 1.04719755, 0.0),
    'right_hand_thumb_1_joint': (5, 0.5, 1.4, -1.04719755, 0.72431163, 0.0),
    'right_hand_thumb_2_joint': (5, 0.5, 1.4, -1.74532925, 0.0, 0.0),
    'right_hand_middle_0_joint': (5, 0.5, 1.4, 0.0, 1.57079632, 0.0),
    'right_hand_middle_1_joint': (5, 0.5, 1.4, 0.0, 1.74532925, 0.0),
    'right_hand_index_0_joint': (5, 0.5, 1.4, 0.0, 1.57079632, 0.0),
    'right_hand_index_1_joint': (5, 0.5, 1.4, 0.0, 1.74532925, 0.0),
}

G1_JOINT_NAMES = tuple(JOINTS)
LEG_JOINT_NAMES = G1_JOINT_NAMES[:12]
UPPER_JOINT_NAMES = G1_JOINT_NAMES[12:]
LEG_DEFAULTS = tuple(JOINTS[name][5] for name in LEG_JOINT_NAMES)
JOINT_LIMITS = {name: (row[3], row[4]) for name, row in JOINTS.items()}
MOTION_CHECKPOINT = "data/robot/g1/policies/motion.pt"
GAUSSIAN_DIR = "data/robot/g1/gaussians"

# Actual PLY names, including the source assets' ankle spelling.
G1_GAUSSIAN_STEMS = {
    'pelvis': 'pelvis',
    'left_hip_pitch_link': 'left_hip_pitch_link',
    'left_hip_roll_link': 'left_hip_roll_link',
    'left_hip_yaw_link': 'left_hip_yaw_link',
    'left_knee_link': 'left_knee_link',
    'left_ankle_pitch_link': 'left_ankle_pitc_linkh',
    'left_ankle_roll_link': 'left_ankle_roll_link',
    'right_hip_pitch_link': 'right_hip_pitch_link',
    'right_hip_roll_link': 'right_hip_roll_link',
    'right_hip_yaw_link': 'right_hip_yaw_link',
    'right_knee_link': 'right_knee_link',
    'right_ankle_pitch_link': 'right_ankle_pitc_linkh',
    'right_ankle_roll_link': 'right_ankle_roll_link',
    'waist_yaw_link': 'waist_yaw_link',
    'waist_roll_link': 'waist_roll_link',
    'torso_link': 'torso_link',
    'left_shoulder_pitch_link': 'left_shoulder_pitch_link',
    'left_shoulder_roll_link': 'left_shoulder_roll_link',
    'left_shoulder_yaw_link': 'left_shoulder_yaw_link',
    'left_elbow_link': 'left_elbow_link',
    'left_wrist_roll_link': 'left_wrist_roll_link',
    'left_wrist_pitch_link': 'left_wrist_pitch_link',
    'left_wrist_yaw_link': 'left_wrist_yaw_link',
    'right_shoulder_pitch_link': 'right_shoulder_pitch_link',
    'right_shoulder_roll_link': 'right_shoulder_roll_link',
    'right_shoulder_yaw_link': 'right_shoulder_yaw_link',
    'right_elbow_link': 'right_elbow_link',
    'right_wrist_roll_link': 'right_wrist_roll_link',
    'right_wrist_pitch_link': 'right_wrist_pitch_link',
    'right_wrist_yaw_link': 'right_wrist_yaw_link',
    'left_hand_palm_link': 'left_hand_palm_link',
    'left_hand_thumb_0_link': 'left_hand_thumb_0_link',
    'left_hand_thumb_1_link': 'left_hand_thumb_1_link',
    'left_hand_thumb_2_link': 'left_hand_thumb_2_link',
    'left_hand_middle_0_link': 'left_hand_middle_0_link',
    'left_hand_middle_1_link': 'left_hand_middle_1_link',
    'left_hand_index_0_link': 'left_hand_index_0_link',
    'left_hand_index_1_link': 'left_hand_index_1_link',
    'right_hand_palm_link': 'right_hand_palm_link',
    'right_hand_thumb_0_link': 'right_hand_thumb_0_link',
    'right_hand_thumb_1_link': 'right_hand_thumb_1_link',
    'right_hand_thumb_2_link': 'right_hand_thumb_2_link',
    'right_hand_middle_0_link': 'right_hand_middle_0_link',
    'right_hand_middle_1_link': 'right_hand_middle_1_link',
    'right_hand_index_0_link': 'right_hand_index_0_link',
    'right_hand_index_1_link': 'right_hand_index_1_link',
    'head_link': 'head',
}

G1_GAUSSIAN_ALIASES = {'head': 'torso_link', 'left_ankle_pitc_linkh': 'left_ankle_pitch_link', 'right_ankle_pitc_linkh': 'right_ankle_pitch_link'}

G1_LINK_NAMES = (
    'pelvis',
    'pelvis_contour_link',
    'left_hip_pitch_link',
    'left_hip_roll_link',
    'left_hip_yaw_link',
    'left_knee_link',
    'left_ankle_pitch_link',
    'left_ankle_roll_link',
    'right_hip_pitch_link',
    'right_hip_roll_link',
    'right_hip_yaw_link',
    'right_knee_link',
    'right_ankle_pitch_link',
    'right_ankle_roll_link',
    'waist_yaw_link',
    'waist_roll_link',
    'torso_link',
    'logo_link',
    'head_link',
    'imu_in_torso',
    'imu_in_pelvis',
    'd435_link',
    'mid360_link',
    'left_shoulder_pitch_link',
    'left_shoulder_roll_link',
    'left_shoulder_yaw_link',
    'left_elbow_link',
    'left_wrist_roll_link',
    'left_wrist_pitch_link',
    'left_wrist_yaw_link',
    'left_hand_palm_link',
    'left_ee_x_axis',
    'left_ee_y_axis',
    'left_ee_z_axis',
    'left_endeffector',
    'left_hand_thumb_0_link',
    'left_hand_thumb_1_link',
    'left_hand_thumb_2_link',
    'left_hand_middle_0_link',
    'left_hand_middle_1_link',
    'left_hand_index_0_link',
    'left_hand_index_1_link',
    'right_shoulder_pitch_link',
    'right_shoulder_roll_link',
    'right_shoulder_yaw_link',
    'right_elbow_link',
    'right_wrist_roll_link',
    'right_wrist_pitch_link',
    'right_wrist_yaw_link',
    'right_hand_palm_link',
    'ee_x_axis',
    'ee_y_axis',
    'ee_z_axis',
    'endeffector',
    'right_hand_thumb_0_link',
    'right_hand_thumb_1_link',
    'right_hand_thumb_2_link',
    'right_hand_middle_0_link',
    'right_hand_middle_1_link',
    'right_hand_index_0_link',
    'right_hand_index_1_link',
)


G1_CONFIG = RobotConfig(
    name="g1",
    urdf_file="data/robot/g1/urdf/g1_mygym.urdf",
    gaussian_dir=GAUSSIAN_DIR,
    gaussian_files={name: f"{GAUSSIAN_DIR}/{stem}.ply"
                    for name, stem in G1_GAUSSIAN_STEMS.items()},
    pose=Pose(position=(0., 0., .8)),
    fixed=True,
    collision=True,
    visualization=True,
    merge_fixed_links=False,
    joint_names=G1_JOINT_NAMES,
    link_names=G1_LINK_NAMES,
    base_link_name="pelvis",
    initial_joint_positions=tuple(row[5] for row in JOINTS.values()),
    kp={name: row[0] for name, row in JOINTS.items()},
    kd={name: row[1] for name, row in JOINTS.items()},
    force_limit={name: row[2] for name, row in JOINTS.items()},
    joint_lower_limits={name: row[3] for name, row in JOINTS.items()},
    joint_upper_limits={name: row[4] for name, row in JOINTS.items()},
    # None preserves the passive dynamics and speed behavior of the loaded model.
    stiffness=None,
    damping=None,
    armature=None,
    frictionloss=None,
    velocity_limit=None,
    gravity_compensation=0.,
)
CONFIG = G1_CONFIG


def make_g1_config(**overrides) -> RobotConfig:
    """Independent configuration for a run, with optional RobotConfig overrides."""
    if "urdf_file" in overrides:
        overrides.setdefault("file", overrides["urdf_file"])
    elif "file" in overrides:
        overrides["urdf_file"] = overrides["file"]
    return replace(deepcopy(G1_CONFIG), **overrides)


def with_unitree_upper_body_pd(robot: RobotConfig) -> RobotConfig:
    """Apply Unitree RL Lab's G1 29-DoF waist yaw, shoulder and elbow gains."""
    gains = {"waist_yaw_joint": (200.0, 5.0)}
    gains.update({name: (40.0, 1.0) for name in UPPER_JOINT_NAMES
                  if "_shoulder_" in name or name.endswith("_elbow_joint")})
    kp = dict(zip(robot.joint_names, robot.joint_values(robot.kp, robot.joint_names, "kp")))
    kd = dict(zip(robot.joint_names, robot.joint_values(robot.kd, robot.joint_names, "kd")))
    for name, (position_gain, velocity_gain) in gains.items():
        kp[name], kd[name] = position_gain, velocity_gain
    return replace(robot, kp=kp, kd=kd)
