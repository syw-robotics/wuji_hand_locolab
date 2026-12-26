# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Supported motions with periodic targets, followed by a quiet stance."""

from isaaclab.envs.mdp import action_l2
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

import wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.balance import track_balance
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import FINGERS


@configclass
class BalanceRewardsCfg:
    """Reward target tracking without drifting away or falling onto the palm."""

    tracking = RewardTermCfg(
        func=track_balance, weight=16.0, params={"motion": preset(default="dip", sway="sway", wave="wave")}
    )
    alignment = RewardTermCfg(func=mdp.upright_alignment, weight=5.0)
    support = RewardTermCfg(func=mdp.recovered_support, weight=1.5, params={"target_tips": 4, "min_upright": 0.92})
    speed = RewardTermCfg(func=mdp.planar_speed_l2, weight=-6.0)
    spin = RewardTermCfg(func=mdp.spin_after, weight=-0.1, params={"after_s": 0.0})
    posture = RewardTermCfg(
        func=mdp.landing_pose, weight=2.0, params={"asset_cfg": FINGERS, "std": 0.5, "after_s": 2.5}
    )
    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-30.0, params={"asset_cfg": FINGERS})
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.0006, params={"asset_cfg": FINGERS})
    action_l2 = RewardTermCfg(func=action_l2, weight=-0.02)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.025)
