# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import (
    ActionsCfg as WalkingActionsCfg,
)


@configclass
class ActionsCfg:
    """Allow one radian of travel per unit action for large-amplitude motions."""

    joint_pos = WalkingActionsCfg().joint_pos.replace(scale=1.0, alpha=0.8)
