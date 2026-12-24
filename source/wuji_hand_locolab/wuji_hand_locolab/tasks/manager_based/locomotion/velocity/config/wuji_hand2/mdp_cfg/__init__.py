# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

"""Shared selectors in the firmware's joint and fingertip order."""

from isaaclab.managers import SceneEntityCfg

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import DIGITS, TIP_LINK_NAMES, TIP_SENSOR_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.utils.locomotion import FINGER_PAIRS

COMMAND = "twist"
ACTION = "joint_pos"
FINGERS = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)
TIP_CONTACT = SceneEntityCfg("fingertip_contact", body_names=TIP_LINK_NAMES, preserve_order=True)
TIP_LINKS = SceneEntityCfg("robot", body_names=TIP_LINK_NAMES, preserve_order=True)
MAX_SWING_TIPS = 3
GAIT_PERIOD = 0.232
STANCE_RATIO = 0.56


def pair_selectors(pair: str) -> tuple[SceneEntityCfg, SceneEntityCfg, SceneEntityCfg, SceneEntityCfg]:
    """Select the feet, other links, distal links and free joints for the chosen walking pair.

    Keep each distal link next to its sensor pad so ``foot_forces`` can sum the two loads per finger.
    """
    ids = FINGER_PAIRS[pair]
    legs = [f"r_{DIGITS[i]}" for i in ids]
    foot_parts = [name for name in TIP_SENSOR_NAMES if name.startswith(tuple(legs))]
    feet = SceneEntityCfg("ground_contact", body_names=foot_parts, preserve_order=True)
    other = SceneEntityCfg("ground_contact", body_names="(?!(?:" + "|".join(foot_parts) + ")$)r_.*")
    distal = SceneEntityCfg("robot", body_names=[TIP_LINK_NAMES[i] for i in ids], preserve_order=True)
    arms = SceneEntityCfg(
        "robot",
        joint_names=[name for name in JOINT_NAMES if not name.startswith(tuple(legs))],
        preserve_order=True,
    )
    return feet, other, distal, arms


from .actions_cfg import ActionsCfg, BipedActionsCfg
from .commands_cfg import TWIST_STAGES, BipedCommandsCfg, CommandsCfg, maneuver_commands
from .curriculums_cfg import CurlCurriculumCfg, CurriculumCfg
from .events_cfg import BipedEventsCfg, EventsCfg, PlayEventsCfg
from .observations_cfg import BipedObservationsCfg, CriticCfg, ObservationsCfg, PolicyCfg
from .rewards_cfg import BipedRewardsCfg, ManeuverRewardsCfg, RewardsCfg, SmoothRewardsCfg
from .terminations_cfg import BaseTerminationsCfg, BipedTerminationsCfg, TerminationsCfg

__all__ = [
    "ActionsCfg",
    "BipedActionsCfg",
    "TWIST_STAGES",
    "CommandsCfg",
    "BipedCommandsCfg",
    "maneuver_commands",
    "CurriculumCfg",
    "CurlCurriculumCfg",
    "EventsCfg",
    "PlayEventsCfg",
    "BipedEventsCfg",
    "PolicyCfg",
    "CriticCfg",
    "ObservationsCfg",
    "BipedObservationsCfg",
    "RewardsCfg",
    "ManeuverRewardsCfg",
    "SmoothRewardsCfg",
    "BipedRewardsCfg",
    "BaseTerminationsCfg",
    "TerminationsCfg",
    "BipedTerminationsCfg",
]
