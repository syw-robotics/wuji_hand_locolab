# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Self-righting of the free hand after a sideways fall, without external forces or a reference motion."""

from isaaclab.utils import configclass

from .flat_env_cfg import WujiHand2FlipEnvCfg
from .mdp_cfg.recovery_rewards_cfg import RecoveryRewardsCfg


@configclass
class SideRecoveryEnvCfg(WujiHand2FlipEnvCfg):
    """Stand up on the fingertips from the little finger side."""

    rewards: RecoveryRewardsCfg = RecoveryRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.062)
        self.set_fallen_pose()

    def set_fallen_pose(self) -> None:
        """Write the fallen roll range [rad] into the reset event. Call this again after replacing the events."""
        self.events.reset_base.params["pose_range"]["roll"] = (1.75, 1.95)


@configclass
class SideRecoveryEnvCfg_PLAY(SideRecoveryEnvCfg):
    """Restore the fallen pose after applying the shared play events."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.configure_play()
        self.set_fallen_pose()
