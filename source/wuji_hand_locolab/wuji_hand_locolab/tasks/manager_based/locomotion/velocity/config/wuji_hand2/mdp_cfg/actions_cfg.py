# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_POSITION_SCALE


@configclass
class ActionsCfg:
    """Joint position targets around the stance, 0.5 rad per unit of action."""

    joint_pos = mdp.StanceJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        preserve_order=True,
        scale=0.5,
        alpha=0.32,
    )


@configclass
class BipedActionsCfg:
    """Joint position targets around the start pose, scaled by ``HAND2_POSITION_SCALE``."""

    joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=JOINT_NAMES, preserve_order=True, scale=HAND2_POSITION_SCALE
    )
