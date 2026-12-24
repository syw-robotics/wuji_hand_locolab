# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

import math

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import TIP_LINK_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import STANCE_HEIGHT

from . import MAX_SWING_TIPS, TIP_CONTACT

UNSUPPORTED_STEPS = 6


@configclass
class BaseTerminationsCfg:
    """End an episode on timeout or invalid simulation state."""

    time_out = TerminationTermCfg(func=loco_mdp.time_out, time_out=True)
    unstable = TerminationTermCfg(func=mdp.solver_fault)


@configclass
class TerminationsCfg(BaseTerminationsCfg):
    """End walking on palm contact, low clearance, excessive tilt or prolonged loss of support."""

    palm_contact = TerminationTermCfg(func=mdp.palm_on_ground)
    collapsed = TerminationTermCfg(
        func=loco_mdp.root_height_below_minimum, params={"minimum_height": 0.45 * STANCE_HEIGHT}
    )
    flipped = TerminationTermCfg(func=loco_mdp.bad_orientation, params={"limit_angle": math.pi / 2})
    unsupported = TerminationTermCfg(
        func=mdp.Unsupported,
        params={
            "sensor_cfg": TIP_CONTACT,
            "min_stance_tips": len(TIP_LINK_NAMES) - MAX_SWING_TIPS,
            "max_steps": UNSUPPORTED_STEPS,
        },
    )


@configclass
class BipedTerminationsCfg:
    """End the gait on excessive tilt or ground contact above the force limit on a non-walking link."""

    time_out = TerminationTermCfg(func=loco_mdp.time_out, time_out=True)
    non_finite = TerminationTermCfg(func=mdp.solver_fault)
    fall = TerminationTermCfg(func=loco_mdp.bad_orientation, params={"limit_angle": math.radians(70)})
    nonfoot = TerminationTermCfg(func=mdp.biped.nonfoot_ground, params={"threshold": 1.0})
