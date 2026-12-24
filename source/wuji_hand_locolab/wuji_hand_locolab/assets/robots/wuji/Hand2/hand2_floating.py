# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Native Hand2 on a dynamic mount for two-finger walking."""

from isaaclab.assets import ArticulationCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from .hand2_actuators import hand2_actuators
from .hand2_common import HAND2_XML_DIR, hand2_right_cfg

WUJI_HAND2_RIGHT_FLOATING_CFG = hand2_right_cfg(
    HAND2_XML_DIR / "right_floating.xml",
    collision=MujocoCollisionCfg(condim=4, priority=1, solref=(0.01, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.206), joint_pos={".*": 0.0}),
    actuators=hand2_actuators,
)
"""Right hand with a dynamic mount. In the neutral pose the digits point along -Z."""
