# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Free right Wuji Hand 2 that stands on its five fingertips."""

from isaaclab.assets import ArticulationCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from .hand2_common import HAND2_XML_DIR, hand2_right_cfg
from .hand2_free_actuators import FREE_HAND_ACTUATORS, STANCE_HEIGHT, STANCE_JOINT_POS

FREE_XML = HAND2_XML_DIR / "right_free.xml"

WUJI_HAND2_FREE_CFG = hand2_right_cfg(
    FREE_XML,
    collision=MujocoCollisionCfg(condim=4, priority=1, solref=(-1000.0, -100.0), solimp=(0.95, 0.995, 0.001, 0.5, 2.0)),
    torsional_friction=0.0075,
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, STANCE_HEIGHT), joint_pos=STANCE_JOINT_POS),
    actuators=FREE_HAND_ACTUATORS,
)
