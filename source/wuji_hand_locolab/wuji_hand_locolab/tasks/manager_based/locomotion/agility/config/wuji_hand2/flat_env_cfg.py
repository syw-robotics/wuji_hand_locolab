# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Shared timed motions and ground rolls on flat ground."""

from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import HandPlayMixin
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.free_env_cfg import FreeHandEnvCfg
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import (
    BaseTerminationsCfg,
    TerminationsCfg,
)

from .mdp_cfg import ActionsCfg, BalanceRewardsCfg, ObservationsCfg, RewardsCfg


@configclass
class AgilityEnvCfg(FreeHandEnvCfg):
    """Use the episode clock and torque-speed limits without external pushes."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    terminations: BaseTerminationsCfg = BaseTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 3.0
        self.events.push_robot = None


@configclass
class WujiHand2FlipEnvCfg(AgilityEnvCfg):
    """Roll on the ground and return to fingertip support."""

    rewards: RewardsCfg = RewardsCfg()

    def validate_config(self) -> None:
        """Require a common local axis for the target and all roll penalties."""
        terms = (
            self.rewards.flip_rate,
            self.rewards.flip_orientation,
            self.rewards.axis_gravity,
            self.rewards.cross_rate_l2,
        )
        if self.rewards.flip_rate is None or {term.params["axis"] for term in terms if term is not None} not in (
            {0},
            {1},
        ):
            raise ValueError("Select the roll axis with presets=forward or presets=side.")


@configclass
class WujiHand2FlipEnvCfg_PLAY(HandPlayMixin, WujiHand2FlipEnvCfg):
    pass


@configclass
class WujiHand2BalanceEnvCfg(AgilityEnvCfg):
    """Keep the palm off the ground and track a periodic balance target."""

    rewards: BalanceRewardsCfg = BalanceRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


@configclass
class WujiHand2BalanceEnvCfg_PLAY(HandPlayMixin, WujiHand2BalanceEnvCfg):
    pass
