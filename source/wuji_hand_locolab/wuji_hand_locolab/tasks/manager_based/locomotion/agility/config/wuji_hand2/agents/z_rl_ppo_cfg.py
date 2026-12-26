# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""PPO runner settings for Wuji Hand 2 balance, jumps, ground rolls and recovery."""

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.agents.z_rl_ppo_cfg import (
    WujiHand2LocoPPORunnerCfg,
)


@configclass
class WujiHand2FlipPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Train a roll with 24 control steps per PPO rollout."""

    num_steps_per_env = 24
    max_iterations = 3000
    experiment_name = preset(default="wuji_hand2_flip", forward="wuji_hand2_flip", side="wuji_hand2_side_flip")
    run_name = "wh120_hand_flip"


@configclass
class WujiHand2SideRecoveryPPORunnerCfg(WujiHand2FlipPPORunnerCfg):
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
    num_steps_per_env = 24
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
    num_steps_per_env = 24
    max_iterations = 801
    save_interval = 100

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.25
        self.algorithm.num_mini_batches = 4
        self.algorithm.entropy_coef = 0.0005
