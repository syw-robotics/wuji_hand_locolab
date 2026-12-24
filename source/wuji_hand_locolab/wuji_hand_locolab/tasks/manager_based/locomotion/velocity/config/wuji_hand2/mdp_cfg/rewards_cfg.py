# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import STANCE_HEIGHT

from . import COMMAND, FINGERS, GAIT_PERIOD, MAX_SWING_TIPS, STANCE_RATIO, TIP_CONTACT, TIP_LINKS

SUPPORT_RADIUS_M = 0.012

GRACE_STEPS = 3


@configclass
class RewardsCfg:
    """Rewards for following the twist on the fingertips, upright, near the stance and without slipping or jerking."""

    five_finger_support = RewardTermCfg(
        func=mdp.FiveFingerSupport,
        weight=0.0,
        params={
            "sensor_cfg": TIP_CONTACT,
            "command_name": COMMAND,
            "min_load": 0.2,
            "target_duty": 0.32,
            "swing_time": 0.18,
            "time_constant": 0.32,
        },
    )
    weakest_support = RewardTermCfg(
        func=mdp.WeakestSupport, weight=0.0, params={"sensor_cfg": TIP_CONTACT, "time_constant": 0.48, "target": 0.32}
    )
    participation = RewardTermCfg(
        func=mdp.FingerParticipation,
        weight=0.0,
        params={
            "sensor_cfg": TIP_CONTACT,
            "min_load": 0.2,
            "time_constant": 0.4,
            "min_support": 0.25,
            "min_release": 0.12,
        },
    )
    twist_error = RewardTermCfg(
        func=mdp.twist_error, weight=0.0, params={"command_name": COMMAND, "linear_scale": 0.03, "yaw_scale": 0.10}
    )
    tip_hover = RewardTermCfg(func=mdp.tip_hover, weight=0.0, params={"free_height": 0.012})
    track_planar_velocity = RewardTermCfg(
        func=mdp.track_planar_velocity, weight=2.0, params={"command_name": COMMAND, "std": 0.05}
    )
    track_yaw_rate = RewardTermCfg(
        func=loco_mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": COMMAND, "std": 0.15}
    )
    stance_height = RewardTermCfg(
        func=mdp.stance_height, weight=0.5, params={"target_height": STANCE_HEIGHT, "std": 0.025}
    )
    upright = RewardTermCfg(func=mdp.upright, weight=1.0, params={"std": 0.5})
    com_over_support = RewardTermCfg(
        func=mdp.ComOverSupport,
        weight=0.5,
        params={"sensor_cfg": TIP_CONTACT, "support_radius": SUPPORT_RADIUS_M, "scale": 0.015},
    )
    excess_swing_tips = RewardTermCfg(
        func=mdp.excess_swing_tips, weight=-0.2, params={"sensor_cfg": TIP_CONTACT, "max_swing_tips": MAX_SWING_TIPS}
    )
    air_time = RewardTermCfg(
        func=mdp.air_time_bonus,
        weight=0.5,
        params={
            "sensor_cfg": TIP_CONTACT,
            "command_name": COMMAND,
            "target_time": 0.12,
            "max_bonus_time": 0.30,
            "command_threshold": 0.05,
            "grace_steps": GRACE_STEPS,
        },
    )
    swing_clearance = RewardTermCfg(
        func=mdp.swing_clearance, weight=-20.0, params={"sensor_cfg": TIP_CONTACT, "target_height": 0.018}
    )
    fingertip_slip = RewardTermCfg(
        func=mdp.stance_slip, weight=-0.05, params={"sensor_cfg": TIP_CONTACT, "tip_cfg": TIP_LINKS}
    )
    touchdown_force = RewardTermCfg(
        func=mdp.touchdown_force,
        weight=-0.002,
        params={"sensor_cfg": TIP_CONTACT, "force_threshold": 1.5, "grace_steps": GRACE_STEPS},
    )
    pose = RewardTermCfg(func=mdp.posture, weight=0.2, params={"asset_cfg": FINGERS, "std": 0.35})
    alive = RewardTermCfg(func=loco_mdp.is_alive, weight=0.2)
    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": FINGERS})
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.1)
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": FINGERS})
    joint_torques_l2 = RewardTermCfg(func=loco_mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})
    footsteps = RewardTermCfg(
        func=mdp.FingertipSteps,
        weight=0.0,
        params={"sensor_cfg": TIP_CONTACT, "min_time": 0.08, "min_lift": 0.005, "floor_speed": 0.18},
    )
    rocking = RewardTermCfg(func=loco_mdp.ang_vel_xy_l2, weight=0.0)
    vertical = RewardTermCfg(func=loco_mdp.lin_vel_z_l2, weight=0.0)
    joint_jerk = RewardTermCfg(func=mdp.JointJerk, weight=0.0, params={"scale": 3000.0})


@configclass
class ManeuverRewardsCfg(RewardsCfg):
    """Track twist over a gait cycle to tolerate brief velocity changes at touchdown."""

    ground_twist = RewardTermCfg(
        func=mdp.GroundTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.03, "yaw_std": 0.06, "time_constant": 0.5},
    )
    smooth_twist = RewardTermCfg(
        func=mdp.SmoothedTwistTracking,
        weight=3.0,
        params={"command_name": COMMAND, "planar_std": 0.04, "yaw_std": 0.12, "time_constant": 0.18},
    )


@configclass
class SmoothRewardsCfg(ManeuverRewardsCfg):
    """Adds costs on uneven action increments and on joint acceleration."""

    smoothness = RewardTermCfg(func=loco_mdp.action_smoothness_l2, weight=-0.04)
    joint_acc = RewardTermCfg(func=loco_mdp.joint_acc_l2, weight=-1.6e-6)


@configclass
class BipedRewardsCfg:
    """Rewards for following the command with two fingers that step in time with the gait clock."""

    twist_error = RewardTermCfg(
        func=mdp.twist_error, weight=0.0, params={"command_name": COMMAND, "linear_scale": 0.025, "yaw_scale": 0.08}
    )
    joint_jerk = RewardTermCfg(func=mdp.JointJerk, weight=0.0, params={"scale": 3000.0})
    ground_twist = RewardTermCfg(
        func=mdp.GroundTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.025, "yaw_std": 0.06, "time_constant": 2 * GAIT_PERIOD},
    )
    track_planar_velocity = RewardTermCfg(
        func=loco_mdp.track_lin_vel_xy_exp, weight=2.5, params={"command_name": COMMAND, "std": 0.112}
    )
    track_yaw_rate = RewardTermCfg(
        func=loco_mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": COMMAND, "std": 0.707}
    )
    smooth_twist = RewardTermCfg(
        func=mdp.SmoothedTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.055, "yaw_std": 0.19, "time_constant": GAIT_PERIOD},
    )
    tilt = RewardTermCfg(func=loco_mdp.flat_orientation_l2, weight=-2.0)
    rocking = RewardTermCfg(func=loco_mdp.ang_vel_xy_l2, weight=-0.05)
    vertical = RewardTermCfg(func=loco_mdp.lin_vel_z_l2, weight=-5.0)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.025)
    smoothness = RewardTermCfg(func=loco_mdp.action_smoothness_l2, weight=-0.004)
    joint_acc = RewardTermCfg(func=loco_mdp.joint_acc_l2, weight=-2.5e-7)
    joint_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-10.0)
    failure = RewardTermCfg(func=loco_mdp.is_terminated, weight=-150.0)
    alive = RewardTermCfg(func=loco_mdp.is_alive, weight=0.8)
    gait = RewardTermCfg(
        func=mdp.biped.clock_match,
        weight=0.65,
        params={"period": GAIT_PERIOD, "stance": STANCE_RATIO, "command_name": COMMAND},
    )
    clearance = RewardTermCfg(
        func=mdp.biped.step_height,
        weight=-18.0,
        params={
            "height": 0.015,
            "stance_height": 0.0,
            "smooth": False,
            "period": GAIT_PERIOD,
            "stance": STANCE_RATIO,
            "command_name": COMMAND,
        },
    )
    slip = RewardTermCfg(func=mdp.biped.foot_motion, weight=-0.65)
    landing = RewardTermCfg(func=mdp.biped.landing_load, weight=-0.01)
    arms = RewardTermCfg(func=loco_mdp.joint_deviation_l2, weight=-0.5)
    arm_speed = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=0.0)
