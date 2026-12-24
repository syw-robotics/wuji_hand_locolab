# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import HAND2_POSITION_SCALE


@configclass
class BipedActionsCfg:
    """Joint position targets around the start pose, scaled by ``HAND2_POSITION_SCALE``."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=HAND2_JOINT_SDK_NAMES, preserve_order=True, scale=HAND2_POSITION_SCALE
    )
