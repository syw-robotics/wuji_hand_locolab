# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Self-righting of the free hand after a sideways fall, without external forces or a reference motion."""

from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import HandPlayMixin

from .flat_env_cfg import WujiHand2FlipEnvCfg
from .mdp_cfg import RecoveryRewardsCfg


@configclass
class WujiHand2SideRecoveryEnvCfg(WujiHand2FlipEnvCfg):
    """Stand up on the fingertips from the little finger side."""

    rewards: RecoveryRewardsCfg = RecoveryRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.062)
        self.events.reset_base.params["pose_range"]["roll"] = (1.75, 1.95)


@configclass
class WujiHand2SideRecoveryEnvCfg_PLAY(HandPlayMixin, WujiHand2SideRecoveryEnvCfg):
    """Start playback from the same fallen pose used in training."""
