# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

import math

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import STANCE_HEIGHT
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import TIP_LINK_NAMES

from . import MAX_SWING_TIPS, TIP_CONTACT

UNSUPPORTED_STEPS = 6


@configclass
class BaseTerminationsCfg:
    """End an episode on timeout or invalid simulation state."""

    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    unstable = TerminationTermCfg(func=mdp.non_finite_state)


@configclass
class TerminationsCfg(BaseTerminationsCfg):
    """End walking on palm contact, low clearance, excessive tilt or prolonged loss of support."""

    palm_contact = TerminationTermCfg(func=mdp.palm_on_ground)
    collapsed = TerminationTermCfg(func=mdp.low_root, params={"minimum_height": 0.45 * STANCE_HEIGHT})
    flipped = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.pi / 2})
    unsupported = TerminationTermCfg(
        func=mdp.Unsupported,
        params={
            "sensor_cfg": TIP_CONTACT,
            "min_stance_tips": len(TIP_LINK_NAMES) - MAX_SWING_TIPS,
            "max_steps": UNSUPPORTED_STEPS,
        },
    )
