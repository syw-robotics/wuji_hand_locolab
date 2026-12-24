# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""PPO runner settings for the Wuji Hand 2 roll and recovery tasks, based on the walking runner."""

from isaaclab.utils import configclass

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.agents.z_rl_ppo_cfg import (
    WujiHand2LocoPPORunnerCfg,
)


@configclass
class WujiHand2FlipPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Train a forward roll with 24 control steps per PPO rollout."""

    num_steps_per_env = 24
    max_iterations = 3000
    experiment_name = "wuji_hand2_flip"
    run_name = "wh120_hand_flip"


@configclass
class WujiHand2SideFlipPPORunnerCfg(WujiHand2FlipPPORunnerCfg):
    """Use the roll training schedule with a separate side-roll checkpoint directory."""

    experiment_name = "wuji_hand2_side_flip"
    run_name = "wh120_hand_side_flip"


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
