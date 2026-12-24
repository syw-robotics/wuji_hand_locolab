# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp

from .....mdp import GroundTwistTracking, JointJerk, SmoothedTwistTracking, biped, twist_error
from .. import COMMAND
from . import PERIOD, STANCE


@configclass
class BipedRewardsCfg:
    """Rewards for following the command with two fingers that step in time with the gait clock."""

    twist_error = RewardTermCfg(
        func=twist_error, weight=0.0, params={"command_name": COMMAND, "linear_scale": 0.025, "yaw_scale": 0.08}
    )
    joint_jerk = RewardTermCfg(func=JointJerk, weight=0.0, params={"scale": 3000.0})
    ground_twist = RewardTermCfg(
        func=GroundTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.025, "yaw_std": 0.06, "time_constant": 2 * PERIOD},
    )
    track_planar_velocity = RewardTermCfg(
        func=mdp.track_lin_vel_xy_exp, weight=2.5, params={"command_name": COMMAND, "std": 0.112}
    )
    track_yaw_rate = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": COMMAND, "std": 0.707}
    )
    smooth_twist = RewardTermCfg(
        func=SmoothedTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.055, "yaw_std": 0.19, "time_constant": PERIOD},
    )
    tilt = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.0)
    rocking = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)
    vertical = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-5.0)
    action_rate_l2 = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.025)
    smoothness = RewardTermCfg(func=mdp.action_smoothness_l2, weight=-0.004)
    joint_acc = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0)
    failure = RewardTermCfg(func=mdp.is_terminated, weight=-150.0)
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.8)
    gait = RewardTermCfg(
        func=biped.clock_match, weight=0.65, params={"period": PERIOD, "stance": STANCE, "command_name": COMMAND}
    )
    clearance = RewardTermCfg(
        func=biped.step_height,
        weight=-18.0,
        params={
            "height": 0.015,
            "stance_height": 0.0,
            "smooth": False,
            "period": PERIOD,
            "stance": STANCE,
            "command_name": COMMAND,
        },
    )
    slip = RewardTermCfg(func=biped.foot_motion, weight=-0.65)
    landing = RewardTermCfg(func=biped.landing_load, weight=-0.01)
    arms = RewardTermCfg(func=mdp.joint_deviation_l2, weight=-0.5)
    arm_speed = RewardTermCfg(func=mdp.joint_vel_l2, weight=0.0)
