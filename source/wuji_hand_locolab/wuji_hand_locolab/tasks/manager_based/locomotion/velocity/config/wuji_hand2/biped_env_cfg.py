# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Two-finger walking with the native right hand on a dynamic mount."""

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import (
    HAND2_JOINT_SDK_NAMES,
    HAND2_POSITION_SCALE,
    fingertip_frames_cfg,
)
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_floating import WUJI_HAND2_RIGHT_FLOATING_CFG
from wuji_hand_locolab.utils.locomotion import FINGER_PAIRS

from .base_env_cfg import GROUND, HandBaseEnvCfg, HandPlayMixin, HandSceneCfg
from .mdp_cfg import (
    BipedActionsCfg,
    BipedCommandsCfg,
    BipedEventsCfg,
    BipedObservationsCfg,
    BipedRewardsCfg,
    BipedTerminationsCfg,
    CurlCurriculumCfg,
    pair_selectors,
)


# Initial poses adapted from Project SuperDex assets/tasks/wuji_walk/generate.py
# (Apache-2.0). The longest finger bends to level its pad with the shorter one.
def biped_pose(pair: str) -> ArticulationCfg.InitialStateCfg:
    """Set the joint angles and mount height for the index–middle (IM) or middle–ring (MR) stance."""
    thumb = (0.6, 0.0, 0.6, 0.6)
    tucked = (1.2, 0.3, 1.2, 0.8)
    straight = (0.0,) * 4
    if pair == "IM":
        q = thumb + straight + (-0.27, 0.0, 0.6, 0.24) + (1.2, 0.0, 1.2, 0.8) + tucked
        z = 0.2052
    elif pair == "MR":
        q = thumb + tucked + (-0.36, 0.0, 0.8, 0.32) + straight + tucked
        z = 0.2007
    else:
        raise ValueError(pair)
    return ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, z), joint_pos=dict(zip(HAND2_JOINT_SDK_NAMES, q, strict=True))
    )


@configclass
class BipedSceneCfg(HandSceneCfg):
    """Measure fingertip poses and ground contacts on all hand links."""

    robot: ArticulationCfg = WUJI_HAND2_RIGHT_FLOATING_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sites: FrameTransformerCfg = fingertip_frames_cfg(robot)

    ground_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_.*",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
        history_length=4,
    )


@configclass
class WujiHand2BipedEnvCfg(HandBaseEnvCfg):
    """Walk along local +Y on two alternating fingers.

    Set the finger pair and curl mode at construction. They determine the reset pose, contact selectors and action
    scales before Hydra applies overrides.
    """

    curriculum: CurlCurriculumCfg | None = None
    pair: str = "IM"
    curled: bool = False

    scene: BipedSceneCfg = BipedSceneCfg(num_envs=4096)
    observations: BipedObservationsCfg = BipedObservationsCfg()
    actions: BipedActionsCfg = BipedActionsCfg()
    commands: BipedCommandsCfg = BipedCommandsCfg()
    rewards: BipedRewardsCfg = BipedRewardsCfg()
    terminations: BipedTerminationsCfg = BipedTerminationsCfg()
    events: BipedEventsCfg = BipedEventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20.0
        self.scene.robot.init_state = biped_pose(self.pair)
        feet, other, distal, arms = pair_selectors(self.pair)
        if self.curled:
            self.curriculum = CurlCurriculumCfg()
            # Derive residuals from the native drives on every config copy. Only the three free digits shrink.
            scale = HAND2_POSITION_SCALE.copy()
            for name in arms.joint_names:
                scale[name] *= 0.04
            self.actions.joint_pos.scale = scale
            self.rewards.twist_error.weight = -0.7
            self.rewards.arm_speed.weight = -0.08
            self.rewards.arms.weight = -3.0
        self.observations.critic.load.params["sensor_cfg"] = feet
        self.rewards.gait.params["sensor_cfg"] = feet.copy()
        self.rewards.clearance.params["tip_indices"] = FINGER_PAIRS[self.pair]
        self.rewards.slip.params = {
            "sensor_cfg": feet.copy(),
            "asset_cfg": distal,
            "tip_indices": FINGER_PAIRS[self.pair],
        }
        self.rewards.arms.params = {"asset_cfg": arms}
        self.rewards.arm_speed.params = {"asset_cfg": arms.copy()}
        self.rewards.landing.params = {"sensor_cfg": feet.copy()}
        self.terminations.nonfoot.params["sensor_cfg"] = other

    def _playback_fields(self):
        """Keep the actor, critic and both gait rewards on the clock used in training."""
        yield from super()._playback_fields()
        yield "observations.policy.phase.params", self.observations.policy.phase.params, ("period",)
        yield "observations.critic.phase.params", self.observations.critic.phase.params, ("period",)
        yield "rewards.gait.params", self.rewards.gait.params, ("period",)
        yield "rewards.clearance.params", self.rewards.clearance.params, ("period",)

    def configure_play(self) -> None:
        """Drop the curriculum as well, so curled variants play with their final action scales."""
        super().configure_play()
        self.curriculum = None


@configclass
class WujiHand2IndexMiddleEnvCfg(WujiHand2BipedEnvCfg):
    pair: str = "IM"


@configclass
class WujiHand2IndexMiddleEnvCfg_PLAY(HandPlayMixin, WujiHand2IndexMiddleEnvCfg):
    pass


@configclass
class WujiHand2MiddleRingEnvCfg(WujiHand2BipedEnvCfg):
    pair: str = "MR"


@configclass
class WujiHand2MiddleRingEnvCfg_PLAY(HandPlayMixin, WujiHand2MiddleRingEnvCfg):
    pass


@configclass
class WujiHand2HighStepEnvCfg(WujiHand2BipedEnvCfg):
    """Increase swing clearance while limiting wrist motion and motion of the three unused fingers."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.smooth_twist.weight = 1.3
        self.rewards.smooth_twist.params.update(planar_std=0.04, yaw_std=0.12)
        if not self.curled:
            self.rewards.arm_speed.weight = -0.007
            self.rewards.arms.weight = -1.6
        self.rewards.joint_acc.weight = -1.2e-6
        self.rewards.smoothness.weight = -0.011
        self.rewards.action_rate_l2.weight = -0.034
        self.rewards.tilt.weight = -3.0
        self.rewards.gait.weight = 0.85
        self.rewards.clearance.weight = -95.0
        self.rewards.slip.weight = -1.25


@configclass
class WujiHand2IndexMiddleHighEnvCfg(WujiHand2HighStepEnvCfg):
    pair: str = "IM"


@configclass
class WujiHand2IndexMiddleHighEnvCfg_PLAY(HandPlayMixin, WujiHand2IndexMiddleHighEnvCfg):
    pass


@configclass
class WujiHand2MiddleRingHighEnvCfg(WujiHand2HighStepEnvCfg):
    pair: str = "MR"


@configclass
class WujiHand2MiddleRingHighEnvCfg_PLAY(HandPlayMixin, WujiHand2MiddleRingHighEnvCfg):
    pass


@configclass
class WujiHand2IndexMiddleCurlEnvCfg(WujiHand2IndexMiddleEnvCfg):
    curled: bool = True


@configclass
class WujiHand2IndexMiddleCurlEnvCfg_PLAY(HandPlayMixin, WujiHand2IndexMiddleCurlEnvCfg):
    pass


@configclass
class WujiHand2MiddleRingCurlEnvCfg(WujiHand2MiddleRingEnvCfg):
    curled: bool = True


@configclass
class WujiHand2MiddleRingCurlEnvCfg_PLAY(HandPlayMixin, WujiHand2MiddleRingCurlEnvCfg):
    pass


@configclass
class WujiHand2IndexMiddleHighCurlEnvCfg(WujiHand2IndexMiddleHighEnvCfg):
    curled: bool = True


@configclass
class WujiHand2IndexMiddleHighCurlEnvCfg_PLAY(HandPlayMixin, WujiHand2IndexMiddleHighCurlEnvCfg):
    pass


@configclass
class WujiHand2MiddleRingHighCurlEnvCfg(WujiHand2MiddleRingHighEnvCfg):
    curled: bool = True


@configclass
class WujiHand2MiddleRingHighCurlEnvCfg_PLAY(HandPlayMixin, WujiHand2MiddleRingHighCurlEnvCfg):
    pass
