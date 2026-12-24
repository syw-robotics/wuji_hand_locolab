# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.flip.mdp as mdp
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.observations_cfg import (
    CriticCfg as WalkCriticCfg,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.observations_cfg import (
    PolicyCfg as WalkPolicyCfg,
)


@configclass
class PolicyCfg(WalkPolicyCfg):
    """Replace the velocity command with six phase channels for the roll and recovery policies."""

    command = ObservationTermCfg(func=mdp.episode_phase)


@configclass
class CriticCfg(WalkCriticCfg):
    """Use phase in place of the command and omit fingertip air times from the critic inputs."""

    command = ObservationTermCfg(func=mdp.episode_phase)
    fingertip_air_time = None


@configclass
class ObservationsCfg:
    """Observations for motions that follow the episode clock instead of a command."""

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
