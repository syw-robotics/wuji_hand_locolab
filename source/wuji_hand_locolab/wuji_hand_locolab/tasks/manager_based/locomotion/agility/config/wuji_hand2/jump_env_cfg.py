# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Timed takeoff from a flat surface and landing on the fingertips."""

from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import (
    GROUND,
    HandPlayMixin,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.free_env_cfg import HandLocoSceneCfg
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import TerminationsCfg

from .flat_env_cfg import AgilityEnvCfg
from .mdp_cfg import JumpRewardsCfg


@configclass
class JumpSceneCfg(HandLocoSceneCfg):
    """Check the entire hand against the floor, including the proximal links."""

    ground_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_.*",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
    )


@configclass
class WujiHand2JumpEnvCfg(AgilityEnvCfg):
    """Allow flight while retaining the walking task's fall conditions."""

    scene: JumpSceneCfg = JumpSceneCfg(num_envs=4096)
    rewards: JumpRewardsCfg = JumpRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg(unsupported=None)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 1.8


@configclass
class WujiHand2JumpEnvCfg_PLAY(HandPlayMixin, WujiHand2JumpEnvCfg):
    pass
