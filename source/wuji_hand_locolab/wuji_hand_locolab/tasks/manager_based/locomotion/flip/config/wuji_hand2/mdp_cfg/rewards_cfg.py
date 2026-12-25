# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

import math

from isaaclab.envs.mdp import action_l2
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.flip.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import STANCE_HEIGHT
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import FINGERS
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import stance_height

FLIP_START_S = 0.5

FLIP_S = 1.0

FORWARD, SIDE = 1, 0

LAND_S = FLIP_START_S + FLIP_S + 0.3

FLIP_WINDOW_S = (FLIP_START_S, FLIP_START_S + FLIP_S)


@configclass
class RewardsCfg:
    """Stand, turn once about the roll axis and land on the fingertips, on a fixed schedule of episode time."""

    flip_rate = RewardTermCfg(
        func=mdp.flip_rate,
        weight=5.0,
        params={"window_s": FLIP_WINDOW_S, "max_rate": 0.8 * 2.0 * math.pi / FLIP_S, "axis": FORWARD},
    )
    yaw_rate = RewardTermCfg(func=mdp.yaw_rate_abs, weight=-1.0)
    flip_orientation = RewardTermCfg(
        func=mdp.flip_orientation,
        weight=-10.0,
        params={"start_s": FLIP_START_S, "duration_s": FLIP_S, "axis": FORWARD},
    )
    spin_after = RewardTermCfg(func=mdp.spin_after, weight=-0.05, params={"after_s": FLIP_START_S + FLIP_S})
    early_liftoff = RewardTermCfg(
        func=mdp.early_liftoff, weight=-30.0, params={"until_s": FLIP_START_S, "clearance": 0.01}
    )
    standing_height = RewardTermCfg(
        func=mdp.standing_height,
        weight=-10.0,
        params={"target_height": STANCE_HEIGHT, "before_s": 0.4, "after_s": LAND_S},
    )
    landing_pose = RewardTermCfg(
        func=mdp.landing_pose, weight=2.0, params={"asset_cfg": FINGERS, "std": 0.35, "after_s": LAND_S}
    )
    roll_over_palm = RewardTermCfg(
        func=mdp.roll_over_palm,
        weight=0.0,
        params={"window_s": (FLIP_START_S + 0.3 * FLIP_S, FLIP_START_S + 0.7 * FLIP_S)},
    )
    # Activate during landing refinement, once the policy has learned the turn.
    landing_support = RewardTermCfg(
        func=mdp.recovered_support, weight=0.0, params={"after_s": LAND_S, "target_tips": 4}
    )
    axis_gravity = RewardTermCfg(func=mdp.axis_gravity, weight=-10.0, params={"axis": FORWARD})
    cross_rate_l2 = RewardTermCfg(func=mdp.cross_rate_l2, weight=-0.02, params={"axis": FORWARD})
    planar_speed_l2 = RewardTermCfg(func=mdp.planar_speed_l2, weight=-2.0)
    palm_touch = RewardTermCfg(
        func=mdp.palm_touch, weight=-20.0, params={"before_s": FLIP_START_S, "after_s": FLIP_START_S + FLIP_S}
    )
    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-45.0, params={"asset_cfg": FINGERS})
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": FINGERS})
    # Penalize the policy output before the hand action clips it to [-1, 1].
    action_l2 = RewardTermCfg(func=action_l2, weight=-0.004)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.001)
    joint_torques_l2 = RewardTermCfg(func=loco_mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})


@configclass
class SideRewardsCfg(RewardsCfg):
    """Use the local X axis for all side-roll targets and rate penalties."""

    def __post_init__(self) -> None:
        for term in (self.flip_rate, self.flip_orientation, self.axis_gravity, self.cross_rate_l2):
            term.params["axis"] = SIDE


@configclass
class RecoveryRewardsCfg:
    """Reward a stable return to fingertip support at the nominal stance height."""

    alignment = RewardTermCfg(func=mdp.upright_alignment, weight=5.0)
    support = RewardTermCfg(func=mdp.recovered_support, weight=3.0)
    height = RewardTermCfg(func=stance_height, weight=12.0, params={"target_height": STANCE_HEIGHT, "std": 0.055})
    pose = RewardTermCfg(func=mdp.landing_pose, weight=4.0, params={"asset_cfg": FINGERS, "std": 0.5, "after_s": 0.8})
    stillness = RewardTermCfg(func=mdp.spin_after, weight=-0.04, params={"after_s": 1.0})
    travel = RewardTermCfg(func=mdp.planar_speed_l2, weight=-0.5)
    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": FINGERS})
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.005)
    joint_torques_l2 = RewardTermCfg(func=loco_mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})
