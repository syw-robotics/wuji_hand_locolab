# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

from isaaclab.utils import configclass

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import NO_LOAD_SPEED
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.actions_cfg import (
    ActionsCfg as WalkActionsCfg,
)


@configclass
class ActionsCfg:
    """The walking action with twice the range, less smoothing and the motors' torque-speed limit."""

    joint_pos = WalkActionsCfg().joint_pos.replace(scale=1.0, alpha=0.8, no_load_speed=NO_LOAD_SPEED)
