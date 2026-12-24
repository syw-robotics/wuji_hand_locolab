# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

"""Domain randomization, reset noise and pushes of the five-finger tasks."""

import math

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp

from . import FINGERS

ROBOT_CONTACT = EventTermCfg(
    func=mdp.RandomizeHandContact,
    mode="startup",
    params={
        "asset_cfg": SceneEntityCfg("robot"),
        "friction_range": (0.35, 1.4),
        "torsional_scale_range": (0.5, 2.0),
        "stiffness_scale_range": (1.0, 4.0),
    },
)

PD_GAINS = EventTermCfg(
    func=mdp.randomize_actuator_gains,
    mode="startup",
    params={
        "asset_cfg": FINGERS,
        "stiffness_distribution_params": (0.9, 1.1),
        "damping_distribution_params": (0.8, 1.1),
        "operation": "scale",
        "distribution": "log_uniform",
    },
)
ENCODER_BIAS = EventTermCfg(func=mdp.randomize_encoder_bias, mode="startup", params={"bias_range": (-0.01, 0.01)})

ROBOT_LINK_MASS = EventTermCfg(
    func=mdp.randomize_rigid_body_mass,
    mode="startup",
    params={
        "asset_cfg": SceneEntityCfg("robot", body_names=["r_.*_(proximal|proximal_abd|middle|distal)"]),
        "mass_distribution_params": (0.4, 1.5),
        "operation": "scale",
        "distribution": "log_uniform",
    },
)
ROBOT_ARMATURE = EventTermCfg(
    func=mdp.randomize_joint_parameters,
    mode="startup",
    params={
        "asset_cfg": FINGERS,
        "armature_distribution_params": (0.5, 2.0),
        "operation": "scale",
        "distribution": "log_uniform",
    },
)
ROBOT_JOINT_FRICTION = EventTermCfg(
    func=mdp.randomize_joint_parameters,
    mode="startup",
    params={"asset_cfg": FINGERS, "friction_distribution_params": (0.5, 1.5), "operation": "scale"},
)
ROBOT_EFFORT_LIMITS = EventTermCfg(
    func=mdp.randomize_effort_limits, mode="startup", params={"asset_cfg": FINGERS, "scale_range": (0.7, 1.05)}
)
RESET_BASE = EventTermCfg(
    func=mdp.reset_root_state_uniform,
    mode="reset",
    params={
        "pose_range": {
            "x": (-0.005, 0.005),
            "y": (-0.005, 0.005),
            "z": (-0.002, 0.002),
            "roll": (-0.03, 0.03),
            "pitch": (-0.03, 0.03),
            "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {
            "x": (-0.03, 0.03),
            "y": (-0.03, 0.03),
            "z": (-0.03, 0.03),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        },
    },
)

RESET_JOINTS = EventTermCfg(
    func=mdp.reset_joints_by_offset,
    mode="reset",
    params={"position_range": (-0.02, 0.02), "velocity_range": (-0.03, 0.03), "asset_cfg": FINGERS},
)


@configclass
class PlayEventsCfg:
    """Configure the solver and reset pose noise for playback."""

    solver_settings = EventTermCfg(func=mdp.configure_hand_solver, mode="startup")
    reset_base = RESET_BASE
    reset_robot_joints = RESET_JOINTS


@configclass
class EventsCfg(PlayEventsCfg):
    """Randomize the hand at startup and perturb its velocity during training."""

    robot_contact = ROBOT_CONTACT
    pd_gains = PD_GAINS
    encoder_bias = ENCODER_BIAS
    robot_armature = ROBOT_ARMATURE
    robot_joint_friction = ROBOT_JOINT_FRICTION
    robot_effort_limits = ROBOT_EFFORT_LIMITS
    finger_mass = ROBOT_LINK_MASS
    palm_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["r_mount", "r_wrist"]),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={
            "velocity_range": {
                "x": (-0.12, 0.12),
                "y": (-0.12, 0.12),
                "z": (-0.05, 0.05),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.25, 0.25),
            },
        },
    )


@configclass
class BipedEventsCfg:
    """Resets with a random heading and small offsets, without domain randomization or pushes."""

    check_mount = EventTermCfg(func=mdp.biped.check_mount, mode="startup")
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"yaw": (-math.pi, math.pi), "x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": FINGERS, "position_range": (-0.005, 0.005), "velocity_range": (-0.02, 0.02)},
    )
