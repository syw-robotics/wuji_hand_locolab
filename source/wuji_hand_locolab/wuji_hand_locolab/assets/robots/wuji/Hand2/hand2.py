# Copyright (c) 2026, Wuji Technology Co., Ltd.
# Adapted from wuji-mjlab (https://github.com/wuji-technology/wuji-mjlab).
# Original code is licensed under Apache-2.0; see licenses/wuji-mjlab/.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Configuration for the Wuji Hand 2 right hand.

Reference: https://github.com/wuji-technology/wuji-description
"""

from isaaclab.assets.articulation import ArticulationCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from .hand2_actuators import hand2_actuators
from .hand2_common import HAND2_JOINT_SDK_NAMES, HAND2_XML_DIR, hand2_right_cfg

__all__ = ["HAND2_JOINT_SDK_NAMES", "WUJI_HAND2_RIGHT_CFG"]

WUJI_HAND2_RIGHT_CFG = hand2_right_cfg(
    HAND2_XML_DIR / "right_reorient.xml",
    fixed_mount=True,
    # Any link may touch the cube. The hand's contact parameters take priority over the object's.
    collision=MujocoCollisionCfg(condim=3, priority=1, solref=(0.02, 1.5), solimp=(0.9, 0.95, 0.001, 0.5, 2.0)),
    init_state=ArticulationCfg.InitialStateCfg(
        # Palm up: the mount's x, y, z axes point along world y, z, x.
        pos=(0.0, 0.0, 0.5),
        rot=(0.5, 0.5, 0.5, 0.5),
        # Cage grasp around an object resting on the palm.
        joint_pos={
            "r_thumb_cmc_flex": 0.8,
            "r_thumb_cmc_abd": -0.3,
            "r_thumb_mcp": 0.5,
            "r_thumb_ip": 0.4,
            "r_(index|middle)_finger_mcp_flex": 0.45,
            "r_index_finger_mcp_abd": -0.15,
            "r_index_finger_pip": 0.8,
            "r_index_finger_dip": 0.5,
            "r_middle_finger_mcp_abd": 0.0,
            "r_middle_finger_pip": 0.9,
            "r_middle_finger_dip": 0.3,
            "r_ring_finger_mcp_flex": 0.6,
            "r_ring_finger_mcp_abd": 0.15,
            "r_ring_finger_pip": 1.1,
            "r_ring_finger_dip": 0.2,
            "r_pinky_mcp_flex": 1.2,
            "r_pinky_mcp_abd": 0.2,
            "r_pinky_pip": 0.8,
            "r_pinky_dip": 0.4,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=hand2_actuators,
)
"""Configuration for the Wuji Hand 2 right hand, fixed at its mount, with the reorientation collision overlay."""
