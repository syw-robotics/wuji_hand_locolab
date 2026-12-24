# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gait clock and selectors for two-finger walking along local +Y, the palm side."""

from isaaclab.managers import SceneEntityCfg

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import DIGITS

PERIOD = 0.232

STANCE = 0.56

PAIRS = {"IM": (1, 2), "MR": (2, 3)}


def pair_selectors(pair: str):
    """Select the feet, other links, distal links and free joints for the chosen walking pair.

    Keep each distal link next to its sensor pad so ``foot_forces`` can sum the two loads per finger.
    """
    ids = PAIRS[pair]
    legs = [f"r_{DIGITS[i]}" for i in ids]
    foot_parts = [leg + suffix for leg in legs for suffix in ("_distal", "_tip_sensor_frame")]
    feet = SceneEntityCfg("ground_contact", body_names=foot_parts, preserve_order=True)
    other = SceneEntityCfg("ground_contact", body_names="(?!(?:" + "|".join(foot_parts) + ")$)r_.*")
    distal = SceneEntityCfg("robot", body_names=[leg + "_distal" for leg in legs], preserve_order=True)
    arms = SceneEntityCfg(
        "robot",
        joint_names=[name for name in HAND2_JOINT_SDK_NAMES if not name.startswith(tuple(legs))],
        preserve_order=True,
    )
    return feet, other, distal, arms
