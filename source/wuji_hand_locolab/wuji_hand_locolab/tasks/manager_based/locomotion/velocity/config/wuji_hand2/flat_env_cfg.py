# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Five-finger walking on flat ground, and the free-hand scene that the roll and recovery tasks reuse."""

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import FREE_XML, WUJI_HAND2_FREE_CFG
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import fingertip_frames_cfg

from .base_env_cfg import GROUND, HandBaseEnvCfg, HandSceneCfg
from .mdp_cfg.actions_cfg import ActionsCfg
from .mdp_cfg.commands_cfg import TWIST_STAGES, CommandsCfg
from .mdp_cfg.curriculums_cfg import CurriculumCfg
from .mdp_cfg.events_cfg import EventsCfg, PlayEventsCfg
from .mdp_cfg.observations_cfg import ObservationsCfg
from .mdp_cfg.rewards_cfg import RewardsCfg
from .mdp_cfg.terminations_cfg import TerminationsCfg


@configclass
class HandLocoSceneCfg(HandSceneCfg):
    """Free hand with fingertip frames and contact sensors on the fingertips and the palm."""

    robot: ArticulationCfg = WUJI_HAND2_FREE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sites: FrameTransformerCfg = fingertip_frames_cfg(FREE_XML)

    fingertip_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_.*_distal",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
        track_air_time=True,
    )

    palm_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_(mount|wrist)",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
    )


@configclass
class FreeHandEnvCfg(HandBaseEnvCfg):
    """Randomized WH120 hand on flat ground, the common base of the walking, roll and recovery tasks."""

    scene: HandLocoSceneCfg = HandLocoSceneCfg(num_envs=4096)
    events: EventsCfg = EventsCfg()

    def configure_play(self) -> None:
        """Keep reset noise and disable domain randomization and external pushes."""
        super().configure_play()
        self.events = PlayEventsCfg()


@configclass
class WujiHand2FlatEnvCfg(FreeHandEnvCfg):
    """Track planar velocity and yaw commands while balancing on the fingertips."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20.0


@configclass
class WujiHand2FlatEnvCfg_PLAY(WujiHand2FlatEnvCfg):
    """Sample the final curriculum range during playback."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.configure_play()
        twist = self.commands.twist
        twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z = TWIST_STAGES[-1]
        twist.debug_vis = True
        self.curriculum = None
