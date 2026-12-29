# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.envs.mdp import action_l2
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.utils.locomotion import TIP_SUPPORT_N

from . import COMMAND, GAIT_PERIOD, STANCE_RATIO, TIP_CONTACT, TIP_LINKS


@configclass
class RewardsCfg:
    """LocoLab's legged velocity objective at hand scale, plus one five-finger support target.

    The native tracker follows the mount's center of mass. Its horizontal offset from the palm origin is 15 mm, which
    changes the measured speed by at most 7 mm/s at the largest yaw command.
    """

    track_lin_vel_xy_exp = RewardTermCfg(
        func=loco_mdp.track_lin_vel_xy_exp, weight=12.0, params={"command_name": COMMAND, "std": 0.11}
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=loco_mdp.track_ang_vel_z_exp, weight=6.5, params={"command_name": COMMAND, "std": 0.25}
    )
    stuck_penalty = RewardTermCfg(
        func=loco_mdp.stuck_penalty, weight=-4.0, params={"command_name": COMMAND, "velocity_threshold": 0.04}
    )
    five_finger_support = RewardTermCfg(
        func=mdp.FiveFingerSupport,
        weight=5.4,
        params={
            "sensor_cfg": TIP_CONTACT,
            "command_name": COMMAND,
            "min_load": TIP_SUPPORT_N,
            "target_duty": 0.35,
            "weakest_weight": 0.0,
            "time_constant": 0.3,
        },
    )
    feet_slide = RewardTermCfg(
        func=loco_mdp.feet_slide, weight=-3.3, params={"sensor_cfg": TIP_CONTACT, "asset_cfg": TIP_LINKS}
    )
    lin_vel_z_l2 = RewardTermCfg(func=loco_mdp.lin_vel_z_l2, weight=-13.0)
    ang_vel_xy_l2 = RewardTermCfg(func=loco_mdp.ang_vel_xy_l2, weight=-0.15)
    flat_orientation_l2 = RewardTermCfg(func=loco_mdp.flat_orientation_l2, weight=-10.0)
    joint_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-18.0)
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.00072)
    joint_torques_l2 = RewardTermCfg(func=loco_mdp.joint_torques_l2, weight=-5.0e-4)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.045)


@configclass
class OmniRewardsCfg(RewardsCfg):
    """Track the full command range and reward five-finger support from the first update."""

    action_l2 = RewardTermCfg(func=action_l2, weight=-0.01)
    standing_contact = RewardTermCfg(
        func=loco_mdp.feet_standing_contact, weight=-2.0, params={"command_name": COMMAND, "sensor_cfg": TIP_CONTACT}
    )

    def __post_init__(self) -> None:
        self.track_lin_vel_xy_exp.weight = 20.0
        self.track_lin_vel_xy_exp.params["std"] = 0.15
        self.track_ang_vel_z_exp.weight = 10.0
        self.track_ang_vel_z_exp.params["std"] = 0.32
        self.joint_pos_limits.weight = -35.0
        self.stuck_penalty.weight = -2.0
        self.five_finger_support.params["weakest_weight"] = 0.5
        self.five_finger_support.weight = 7.5
        self.action_rate_l2.weight = -0.012
        self.feet_slide.weight = -0.55
        self.joint_vel_l2.weight = -0.00015
        self.ang_vel_xy_l2.weight = -0.08


@configclass
class BipedRewardsCfg:
    """Rewards for following the command with two fingers that step in time with the gait clock."""

    twist_error = RewardTermCfg(
        func=mdp.twist_error, weight=-0.7, params={"command_name": COMMAND, "linear_scale": 0.025, "yaw_scale": 0.08}
    )
    track_planar_velocity = RewardTermCfg(
        func=loco_mdp.track_lin_vel_xy_exp, weight=2.5, params={"command_name": COMMAND, "std": 0.112}
    )
    track_yaw_rate = RewardTermCfg(
        func=loco_mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": COMMAND, "std": 0.707}
    )
    smooth_twist = RewardTermCfg(
        func=mdp.SmoothedTwistTracking,
        weight=1.3,
        params={"command_name": COMMAND, "planar_std": 0.04, "yaw_std": 0.12, "time_constant": GAIT_PERIOD},
    )
    tilt = RewardTermCfg(func=loco_mdp.flat_orientation_l2, weight=-3.0)
    rocking = RewardTermCfg(func=loco_mdp.ang_vel_xy_l2, weight=-0.05)
    vertical = RewardTermCfg(func=loco_mdp.lin_vel_z_l2, weight=-5.0)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.034)
    smoothness = RewardTermCfg(func=loco_mdp.action_smoothness_l2, weight=-0.011)
    joint_acc = RewardTermCfg(func=loco_mdp.joint_acc_l2, weight=-1.2e-06)
    joint_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-10.0)
    failure = RewardTermCfg(func=loco_mdp.is_terminated, weight=-150.0)
    alive = RewardTermCfg(func=loco_mdp.is_alive, weight=0.8)
    gait = RewardTermCfg(
        func=mdp.biped.clock_match,
        weight=0.85,
        params={"period": GAIT_PERIOD, "stance": STANCE_RATIO, "command_name": COMMAND},
    )
    clearance = RewardTermCfg(
        func=mdp.biped.step_height,
        weight=-95.0,
        params={
            "height": 0.015,
            "stance_height": 0.0,
            "smooth": False,
            "period": GAIT_PERIOD,
            "stance": STANCE_RATIO,
            "command_name": COMMAND,
        },
    )
    slip = RewardTermCfg(func=mdp.biped.foot_motion, weight=-1.25)
    landing = RewardTermCfg(func=mdp.biped.landing_load, weight=-0.01)
    arms = RewardTermCfg(func=loco_mdp.joint_deviation_l2, weight=-3.0)
    arm_speed = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.08)
