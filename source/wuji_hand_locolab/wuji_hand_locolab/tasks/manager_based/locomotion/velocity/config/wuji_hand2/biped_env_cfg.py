# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Two-finger walking with the native right hand on a dynamic mount."""

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg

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
    """Alternate two supporting digits while keeping the other three curled."""

    curriculum: CurlCurriculumCfg = CurlCurriculumCfg()
    pair: str = "IM"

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
        # Start from the drive scales on every config copy to avoid shrinking the free fingers twice.
        scale = HAND2_POSITION_SCALE.copy()
        for name in arms.joint_names:
            scale[name] *= 0.04
        self.actions.joint_pos.scale = scale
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

    def validate_config(self) -> None:
        """Reject a late scalar override that would leave the stance and selectors on the original pair."""
        if FINGER_PAIRS.get(self.pair) != self.rewards.clearance.params["tip_indices"]:
            raise ValueError("Select the support digits with presets=im or presets=mr.")

    def _playback_fields(self):
        """Keep the actor, critic and both gait rewards on the clock used in training."""
        yield from super()._playback_fields()
        yield "observations.policy.phase.params", self.observations.policy.phase.params, ("period",)
        yield "observations.critic.phase.params", self.observations.critic.phase.params, ("period",)
        yield "rewards.gait.params", self.rewards.gait.params, ("period",)
        yield "rewards.clearance.params", self.rewards.clearance.params, ("period",)

    def configure_play(self) -> None:
        """Keep the final action scales during playback."""
        super().configure_play()
        self.curriculum = None


@configclass
class WujiHand2BipedEnvCfg_PLAY(HandPlayMixin, WujiHand2BipedEnvCfg):
    pass


@configclass
class WujiHand2BipedPresets(PresetCfg):
    """Select a complete stance so the reset pose, contacts and action scales always agree."""

    im = WujiHand2BipedEnvCfg(pair="IM")
    mr = WujiHand2BipedEnvCfg(pair="MR")
    default = im


@configclass
class WujiHand2BipedPresets_PLAY(PresetCfg):
    im = WujiHand2BipedEnvCfg_PLAY(pair="IM")
    mr = WujiHand2BipedEnvCfg_PLAY(pair="MR")
    default = im
