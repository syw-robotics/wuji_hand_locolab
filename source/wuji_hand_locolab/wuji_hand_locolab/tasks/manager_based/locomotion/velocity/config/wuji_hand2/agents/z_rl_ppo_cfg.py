# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""PPO runner settings for the Wuji Hand 2 walking tasks."""

import math

from z_rl.adaptor.isaaclab import ZRlMLPModelCfg, ZRlOnPolicyRunnerCfg, ZRlPpoAlgorithmCfg

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset


@configclass
class WujiHand2LocoPPORunnerCfg(ZRlOnPolicyRunnerCfg):
    """Train separate actor and critic networks with observation normalization and a fixed learning rate."""

    check_for_nan = True
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    run_name = "wh120_hand_loco"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = ZRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=ZRlMLPModelCfg.GaussianDistributionCfg(init_std=math.exp(-1.5)),
    )
    critic = ZRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = ZRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="fixed",
        desired_kl=0.01,
        optimizer="adam",
        symmetry_augmentation=False,
        gamma=0.99,
        lam=0.95,
        max_grad_norm=1.0,
    )


@configclass
class WujiHand2OmniPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    experiment_name = "wuji_hand2_omni"
    max_iterations = 5801
    save_interval = 200

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.28
        self.algorithm.num_learning_epochs = 4
        self.algorithm.num_mini_batches = 6
        self.algorithm.entropy_coef = 0.0012
        self.algorithm.schedule = "adaptive"
        self.algorithm.desired_kl = 0.025


@configclass
class WujiHand2BipedPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """PPO for two-finger walking, with more exploration and a learning rate that adapts to the KL divergence."""

    experiment_name = preset(default="wuji_hand2_biped_im", im="wuji_hand2_biped_im", mr="wuji_hand2_biped_mr")
    run_name = "biped"
    max_iterations = 4001
    save_interval = 200

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.6
        self.algorithm.num_mini_batches = 4
        self.algorithm.learning_rate = 0.001
        self.algorithm.schedule = "adaptive"
        self.algorithm.entropy_coef = 0.006


@configclass
class WujiHand2PushPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Move a cube along the ground while walking on the fingertips."""

    experiment_name = "wuji_hand2_push_cube"
    run_name = "push_cube"
    max_iterations = 101
    save_interval = 100

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.4
        self.algorithm.num_mini_batches = 4
