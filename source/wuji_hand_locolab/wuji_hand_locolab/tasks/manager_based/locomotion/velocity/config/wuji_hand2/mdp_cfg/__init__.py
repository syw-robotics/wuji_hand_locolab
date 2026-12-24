# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Shared selectors in the firmware's joint and fingertip order."""

from isaaclab.managers import SceneEntityCfg

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import TIP_LINK_NAMES

COMMAND = "twist"

ACTION = "joint_pos"

FINGERS = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)

TIP_CONTACT = SceneEntityCfg("fingertip_contact", body_names=TIP_LINK_NAMES, preserve_order=True)

TIP_LINKS = SceneEntityCfg("robot", body_names=TIP_LINK_NAMES, preserve_order=True)

MAX_SWING_TIPS = 3
