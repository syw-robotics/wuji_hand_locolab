# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Periodic height, tilt and fingertip targets for supported motions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import base_pos_z

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.observations import ROBOT, fingertip_clearance
from wuji_hand_locolab.utils.locomotion import BALANCE_TARGETS

from .observations import episode_time

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_balance(env: ManagerBasedRLEnv, motion: str) -> torch.Tensor:
    """Track two one-second cycles with a half-second of quiet stance on each side."""
    phase = (episode_time(env) - 0.5).clamp(0.0, 2.0) * (2.0 * math.pi)
    if motion == "dip":
        signal, std = base_pos_z(env, ROBOT).squeeze(-1), 0.025
    elif motion == "sway":
        signal, std = env.scene["robot"].data.projected_gravity_b.torch[:, 1], 0.20
    elif motion == "wave":
        signal, std = fingertip_clearance(env)[:, 1], 0.03
    else:
        raise ValueError(f"Unknown balance motion: {motion}")
    start, excursion = BALANCE_TARGETS[motion]
    wave = phase.sin() if motion == "sway" else 0.5 * (1.0 - phase.cos())
    error = (signal - (start + excursion * wave)) / std
    return torch.exp(-error.square()) - 0.15 * error.abs()
