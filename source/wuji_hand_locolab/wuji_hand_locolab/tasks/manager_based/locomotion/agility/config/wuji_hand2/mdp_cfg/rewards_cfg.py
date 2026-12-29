# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.envs.mdp import action_l2
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

import wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import STANCE_HEIGHT
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import FINGERS
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import stance_height
from wuji_hand_locolab.utils.locomotion import FLIP_END_S, FLIP_S, FLIP_START_S, LAND_S

# Local +Y for a forward roll, +X for a side roll.
ROLL_AXIS = preset(default=1, forward=1, side=0)


@configclass
class RewardsCfg:
    """Track one turn about the selected body axis, then recover quiet fingertip support."""

    flip_rate = RewardTermCfg(
        func=mdp.RollProgress,
        weight=16.0,
        params={"window_s": (FLIP_START_S, FLIP_END_S), "settle_s": LAND_S, "axis": ROLL_AXIS},
    )
    flip_orientation = RewardTermCfg(
        func=mdp.flip_orientation,
        weight=-10.0,
        params={"start_s": FLIP_START_S, "duration_s": FLIP_S, "axis": ROLL_AXIS},
    )
    landing_support = RewardTermCfg(
        func=mdp.recovered_support, weight=5.0, params={"after_s": LAND_S, "target_tips": 3, "min_upright": 0.0}
    )
    spin_after = RewardTermCfg(func=mdp.spin_after, weight=-0.1, params={"after_s": LAND_S})

    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-35.0, params={"asset_cfg": FINGERS})
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.0005, params={"asset_cfg": FINGERS})
    # Penalize the policy output before the hand action clips it to [-1, 1].
    action_l2 = RewardTermCfg(func=action_l2, weight=-0.05)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.01)
    joint_torques_l2 = RewardTermCfg(func=loco_mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})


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
