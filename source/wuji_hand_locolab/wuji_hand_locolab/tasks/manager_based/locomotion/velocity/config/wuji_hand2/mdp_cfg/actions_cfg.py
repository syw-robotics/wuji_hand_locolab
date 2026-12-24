# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES as JOINT_NAMES


@configclass
class ActionsCfg:
    """Joint position targets around the stance, 0.5 rad per unit of action."""

    joint_pos = mdp.StanceJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        preserve_order=True,
        scale=0.5,
        alpha=0.5,
    )
