# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""PPO runner settings for the Wuji Hand 2 walking tasks."""

import math

from z_rl.adaptor.isaaclab import ZRlMLPModelCfg, ZRlOnPolicyRunnerCfg, ZRlPpoAlgorithmCfg

from isaaclab.utils import configclass


@configclass
class WujiHand2LocoPPORunnerCfg(ZRlOnPolicyRunnerCfg):
    """Train separate actor and critic networks with observation normalization and a fixed learning rate."""

    check_for_nan = True
    num_steps_per_env = 32
    max_iterations = 10000
    save_interval = 500
    experiment_name = "wuji_hand2_velocity"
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
class WujiHand2ManeuverPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """Shorter training for one maneuver. The policy interface and networks match the flat task."""

    max_iterations = 6001
    save_interval = 200


@configclass
class WujiHand2BipedPPORunnerCfg(WujiHand2LocoPPORunnerCfg):
    """PPO for two-finger walking, with more exploration and a learning rate that adapts to the KL divergence."""

    run_name = "biped"
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 200

    def __post_init__(self) -> None:
        self.actor.distribution_cfg.init_std = 0.6
        self.algorithm.num_mini_batches = 4
        self.algorithm.learning_rate = 0.001
        self.algorithm.schedule = "adaptive"
        self.algorithm.desired_kl = 0.01
        self.algorithm.entropy_coef = 0.006


@configclass
class WujiHand2ForwardPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_forward"


@configclass
class WujiHand2SmoothPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_smooth"


@configclass
class WujiHand2BackwardPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_backward"


@configclass
class WujiHand2StrafePPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_strafe"


@configclass
class WujiHand2PivotPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_pivot"


@configclass
class WujiHand2ArcPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_arc"


@configclass
class WujiHand2OmniPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_omni"
    max_iterations = 10001


@configclass
class WujiHand2OmniSmoothPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_omni_smooth"
    max_iterations = 10001


@configclass
class WujiHand2IndexMiddlePPORunnerCfg(WujiHand2BipedPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_im"


@configclass
class WujiHand2MiddleRingPPORunnerCfg(WujiHand2BipedPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_mr"


@configclass
class WujiHand2IndexMiddleHighPPORunnerCfg(WujiHand2BipedPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_im_high"
    max_iterations = 4001


@configclass
class WujiHand2MiddleRingHighPPORunnerCfg(WujiHand2BipedPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_mr_high"
    max_iterations = 4001


@configclass
class WujiHand2IndexMiddleCurlPPORunnerCfg(WujiHand2IndexMiddlePPORunnerCfg):
    experiment_name = "wuji_hand2_biped_im_curl"


@configclass
class WujiHand2MiddleRingCurlPPORunnerCfg(WujiHand2MiddleRingPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_mr_curl"


@configclass
class WujiHand2IndexMiddleHighCurlPPORunnerCfg(WujiHand2IndexMiddleHighPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_im_high_curl"


@configclass
class WujiHand2MiddleRingHighCurlPPORunnerCfg(WujiHand2MiddleRingHighPPORunnerCfg):
    experiment_name = "wuji_hand2_biped_mr_high_curl"


@configclass
class WujiHand2FiveFingerPPORunnerCfg(WujiHand2ManeuverPPORunnerCfg):
    experiment_name = "wuji_hand2_five_finger"
