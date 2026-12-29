# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""PPO runner settings for Wuji Hand 2 balance, jumps, ground rolls and recovery."""

from z_rl.adaptor.isaaclab import ZRlMLPModelCfg

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.agents.z_rl_ppo_cfg import (
    WujiHand2LocoPPORunnerCfg,
)


@configclass
class RollDistributionCfg(ZRlMLPModelCfg.GaussianDistributionCfg):
    """Expose Z-RL's native exploration bounds in normalized action units."""

    std_range: tuple[float, float] = (0.05, 0.35)


@configclass
class WujiHand2FlipPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Train a forward or sideways ground roll."""

    max_iterations = 3201
    save_interval = 200
    experiment_name = preset(default="wuji_hand2_flip", forward="wuji_hand2_flip", side="wuji_hand2_side_flip")
    run_name = "wh120_hand_flip"

    def __post_init__(self) -> None:
        self.actor.distribution_cfg = preset(
            default=RollDistributionCfg(init_std=0.3),
            beta=ZRlMLPModelCfg.DistributionCfg(class_name="BetaDistribution"),
        )
        # The three-second task is finite. A reversal must cancel earlier progress in full.
        self.algorithm.gamma = 1.0
        self.algorithm.schedule = "adaptive"
        self.algorithm.desired_kl = 0.02
        self.algorithm.lam = 0.97
        self.algorithm.entropy_coef = 0.002


@configclass
class WujiHand2SideRecoveryPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Train recovery with a shorter schedule and a smaller entropy bonus than the rolls."""

    experiment_name = "wuji_hand2_side_recovery"
    run_name = "wh120_hand_recovery"
    max_iterations = 2000
    save_interval = 200

    def __post_init__(self) -> None:
        self.algorithm.entropy_coef = 0.0005
        self.algorithm.learning_rate = 0.0002


@configclass
class WujiHand2JumpPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Use a separate training directory for each takeoff target."""

    experiment_name = preset(default="wuji_hand2_jump", long="wuji_hand2_long_jump", turn="wuji_hand2_jump_turn")
    run_name = "jump"
    max_iterations = 1201
    save_interval = 100

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.35
        self.algorithm.num_mini_batches = 4
        self.algorithm.entropy_coef = 0.002


@configclass
class WujiHand2BalancePPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Use conservative exploration while maintaining support."""

    experiment_name = preset(default="wuji_hand2_dip", sway="wuji_hand2_sway", wave="wuji_hand2_wave")
    run_name = "balance"
    max_iterations = 801
    save_interval = 100

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.25
        self.algorithm.num_mini_batches = 4
        self.algorithm.entropy_coef = 0.0005
