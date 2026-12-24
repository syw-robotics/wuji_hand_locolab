# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Observations of the episode clock, which sets the timing of a roll."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import current_time_s

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def episode_time(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Time since the last reset [s]."""
    return current_time_s(env).squeeze(-1)


def phase_features(time: torch.Tensor) -> torch.Tensor:
    """Sines, then cosines, of phases with periods of 4, 8 and 16 s, shape (..., 6).

    They identify any ``time`` [s] within a span of 16 s.
    """
    # Three fixed frequencies, without copying a host tensor into each observation.
    base = 0.5 * math.pi * time
    phase = torch.stack((base, 0.5 * base, 0.25 * base), dim=-1)
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def episode_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Phase features of the episode time, which tell the policy when to roll."""
    return phase_features(episode_time(env))
