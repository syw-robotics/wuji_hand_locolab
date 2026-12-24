# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp

from .....mdp import biped, non_finite_state


@configclass
class BipedTerminationsCfg:
    """End the gait on excessive tilt or ground contact above the force limit on a non-walking link."""

    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    non_finite = TerminationTermCfg(func=non_finite_state)
    fall = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})
    nonfoot = TerminationTermCfg(func=biped.nonfoot_ground, params={"threshold": 1.0})
