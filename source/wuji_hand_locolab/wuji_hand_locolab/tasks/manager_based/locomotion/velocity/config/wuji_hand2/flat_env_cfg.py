# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Five-finger walking over a staged velocity range on flat ground."""

from isaaclab.utils import configclass

from .free_env_cfg import FreeHandEnvCfg
from .mdp_cfg import TWIST_STAGES, ActionsCfg, CommandsCfg, CurriculumCfg, ObservationsCfg, RewardsCfg, TerminationsCfg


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
