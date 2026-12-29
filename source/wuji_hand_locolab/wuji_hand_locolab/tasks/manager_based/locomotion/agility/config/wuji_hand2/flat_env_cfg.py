# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Shared timed motions and ground rolls on flat ground."""

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import HandPlayMixin
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.free_env_cfg import FreeHandEnvCfg
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import (
    BaseTerminationsCfg,
    TerminationsCfg,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.curriculums_cfg import (
    reward_schedule,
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

    # The observation includes the clock. At three seconds the manoeuvre is over.
    is_finite_horizon = True
    rewards: RewardsCfg = RewardsCfg()
    # First explore the full turn, then tighten alignment with its gravity reference.
    curriculum = preset(default=None, alignment=reward_schedule(48_000, flip_orientation=-40.0, dof_pos_limits=-85.0))

    def __post_init__(self) -> None:
        super().__post_init__()
        self.set_imu_delay(1)
        self.scene.robot.soft_joint_pos_limit_factor = 0.9
        self.actions.joint_pos.alpha = 0.5

    def validate_config(self) -> None:
        """The reference and measured rotation must describe the same axis."""
        measured = self.rewards.flip_rate
        reference = self.rewards.flip_orientation
        if (
            measured is None
            or measured.params["axis"] not in (0, 1)
            or (reference is not None and reference.params["axis"] != measured.params["axis"])
        ):
            raise ValueError("Select the roll axis with presets=forward or presets=side.")


@configclass
class WujiHand2FlipEnvCfg_PLAY(HandPlayMixin, WujiHand2FlipEnvCfg):
    curriculum = preset(default=None, alignment=None)


@configclass
class WujiHand2BalanceEnvCfg(AgilityEnvCfg):
    """Keep the palm off the ground and track a periodic balance target."""

    rewards: BalanceRewardsCfg = BalanceRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


@configclass
class WujiHand2BalanceEnvCfg_PLAY(HandPlayMixin, WujiHand2BalanceEnvCfg):
    pass
