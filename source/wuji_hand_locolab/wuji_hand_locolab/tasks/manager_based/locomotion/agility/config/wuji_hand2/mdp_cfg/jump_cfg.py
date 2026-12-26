# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Jump objectives shared by vertical, forward and turning takeoffs."""

from isaaclab.envs.mdp import action_l2
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

import wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import STANCE_HEIGHT
from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.jump import flight, launch
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import FINGERS


@configclass
class JumpRewardsCfg:
    """Crouch, push off the ground, then absorb the landing and return to stance."""

    launch = RewardTermCfg(
        func=launch,
        weight=14.0,
        params={
            "heading_only": True,
            "forward": preset(default=0.0, long=0.70, turn=0.0),
            "yaw": preset(default=0.0, long=0.0, turn=7.0),
            "progress": preset(default=0.0, long=4.0, turn=0.0),
        },
    )
    # Height shaping helps a new policy discover takeoff. Gate all credit on flight during refinement.
    flight = RewardTermCfg(
        func=flight,
        weight=25.0,
        params={"stance_height": STANCE_HEIGHT, "require_flight": False},
    )
    alignment = RewardTermCfg(func=mdp.upright_alignment, weight=9.0)
    landing_support = RewardTermCfg(func=mdp.recovered_support, weight=2.0, params={"after_s": 1.05, "target_tips": 5})
    landing_pose = RewardTermCfg(
        func=mdp.landing_pose, weight=2.0, params={"asset_cfg": FINGERS, "std": 0.5, "after_s": 1.0}
    )
    stillness = RewardTermCfg(func=mdp.spin_after, weight=-0.08, params={"after_s": 1.0})
    tilt_rate = RewardTermCfg(func=loco_mdp.ang_vel_xy_l2, weight=-0.035)
    standing_height = RewardTermCfg(
        func=mdp.standing_height,
        weight=-750.0,
        params={"target_height": STANCE_HEIGHT, "before_s": 0.25, "after_s": 1.0},
    )
    dof_pos_limits = RewardTermCfg(func=loco_mdp.joint_pos_limits, weight=-30.0, params={"asset_cfg": FINGERS})
    joint_vel_l2 = RewardTermCfg(func=loco_mdp.joint_vel_l2, weight=-0.00035, params={"asset_cfg": FINGERS})
    action_l2 = RewardTermCfg(func=action_l2, weight=-0.01)
    action_rate_l2 = RewardTermCfg(func=loco_mdp.action_rate_l2, weight=-0.012)
