# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Forward and side rolls that end on the fingertips."""

from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import HandPlayMixin
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.free_env_cfg import FreeHandEnvCfg
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import BaseTerminationsCfg

from .mdp_cfg import ActionsCfg, ObservationsCfg, RewardsCfg, SideRewardsCfg


@configclass
class WujiHand2FlipEnvCfg(FreeHandEnvCfg):
    """Roll forward on the ground. Palm contact and inversion are part of the motion."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: BaseTerminationsCfg = BaseTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 3.0
        self.events.push_robot = None

    def _playback_fields(self):
        """Reproduce the torque-speed update rate as well as the policy clock."""
        yield from super()._playback_fields()
        yield "", vars(self), ("decimation",)
        yield "sim", vars(self.sim), ("dt", "render_interval")


@configclass
class WujiHand2FlipEnvCfg_PLAY(HandPlayMixin, WujiHand2FlipEnvCfg):
    pass


@configclass
class WujiHand2SideFlipEnvCfg(WujiHand2FlipEnvCfg):
    """Roll about local +X with the thumb side rising first."""

    rewards: SideRewardsCfg = SideRewardsCfg()


@configclass
class WujiHand2SideFlipEnvCfg_PLAY(HandPlayMixin, WujiHand2SideFlipEnvCfg):
    pass
