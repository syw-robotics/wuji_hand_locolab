# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Five-finger walking with planar velocity and yaw commands on flat ground."""

from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import preset

from .free_env_cfg import FreeHandEnvCfg
from .mdp_cfg import ActionsCfg, CommandsCfg, CurriculumCfg, ObservationsCfg, RewardsCfg, TerminationsCfg


@configclass
class WujiHand2OmniEnvCfg(FreeHandEnvCfg):
    """Track planar velocity and yaw commands while balancing on the fingertips."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg | None = preset(default=None, staged=CurriculumCfg())

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20.0


@configclass
class WujiHand2OmniEnvCfg_PLAY(WujiHand2OmniEnvCfg):
    """Sample the final curriculum range during playback."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.configure_play()
        self.commands.twist.debug_vis = True
        self.curriculum = preset(default=None, staged=None)
