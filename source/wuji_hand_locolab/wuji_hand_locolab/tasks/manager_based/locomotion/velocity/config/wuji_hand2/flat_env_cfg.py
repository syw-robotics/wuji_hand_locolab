# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Five-finger walking with planar velocity and yaw commands on flat ground."""

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

from .free_env_cfg import FreeHandEnvCfg
from .mdp_cfg import ActionsCfg, CommandsCfg, CurriculumCfg, ObservationsCfg, TerminationsCfg
from .mdp_cfg.curriculums_cfg import reward_schedule
from .mdp_cfg.rewards_cfg import OmniRewardsCfg


@configclass
class WujiHand2OmniEnvCfg(FreeHandEnvCfg):
    """Track planar velocity and yaw commands while balancing on the fingertips."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: OmniRewardsCfg = OmniRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum = preset(
        default=reward_schedule(
            48_000,
            action_l2=-0.15,
            track_ang_vel_z_exp=14.0,
            action_rate_l2=-0.045,
            feet_slide=-3.3,
            joint_vel_l2=-0.00072,
            ang_vel_xy_l2=-0.3,
        ),
        staged=CurriculumCfg(),
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20.0
        self.set_imu_delay(1)
        self.scene.fingertip_contact.force_threshold = self.rewards.five_finger_support.params["min_load"]
        self.commands.twist.resampling_time_range = (2.5, 5.5)
        self.scene.robot.soft_joint_pos_limit_factor = 0.9


@configclass
class WujiHand2OmniEnvCfg_PLAY(WujiHand2OmniEnvCfg):
    """Sample the final curriculum range during playback."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.configure_play()
        self.commands.twist.debug_vis = True
        self.curriculum = preset(default=None, staged=None)
