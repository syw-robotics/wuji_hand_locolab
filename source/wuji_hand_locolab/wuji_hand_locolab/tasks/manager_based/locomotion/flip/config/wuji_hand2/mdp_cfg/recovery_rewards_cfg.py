# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.flip.mdp as mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import STANCE_HEIGHT
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import FINGERS
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import stance_height


@configclass
class RecoveryRewardsCfg:
    """Reward a stable return to fingertip support at the nominal stance height."""

    alignment = RewardTermCfg(func=mdp.upright_alignment, weight=5.0)
    support = RewardTermCfg(func=mdp.recovered_support, weight=3.0)
    height = RewardTermCfg(func=stance_height, weight=12.0, params={"target_height": STANCE_HEIGHT, "std": 0.055})
    pose = RewardTermCfg(func=mdp.landing_pose, weight=4.0, params={"asset_cfg": FINGERS, "std": 0.5, "after_s": 0.8})
    stillness = RewardTermCfg(func=mdp.spin_after, weight=-0.04, params={"after_s": 1.0})
    travel = RewardTermCfg(func=mdp.planar_speed_l2, weight=-0.5)
    dof_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": FINGERS})
    action_rate_l2 = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.005)
    joint_torques_l2 = RewardTermCfg(func=mdp.joint_torques_l2, weight=-5.0e-4, params={"asset_cfg": FINGERS})
