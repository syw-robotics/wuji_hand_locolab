# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import STANCE_HEIGHT

from . import COMMAND, FINGERS, MAX_SWING_TIPS, TIP_CONTACT, TIP_LINKS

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
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": COMMAND, "std": 0.15}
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
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.2)
    dof_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": FINGERS})
    action_rate_l2 = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    joint_vel_l2 = RewardTermCfg(func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": FINGERS})
    joint_torques_l2 = RewardTermCfg(func=mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})
    footsteps = RewardTermCfg(
        func=mdp.FingertipSteps,
        weight=0.0,
        params={"sensor_cfg": TIP_CONTACT, "min_time": 0.08, "min_lift": 0.005, "floor_speed": 0.18},
    )
    rocking = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=0.0)
    vertical = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=0.0)
    joint_jerk = RewardTermCfg(func=mdp.JointJerk, weight=0.0, params={"scale": 3000.0})
