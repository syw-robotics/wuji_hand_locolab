# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Takeoff and flight rewards for a timed jump from the fingertips."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import base_pos_z
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.observations import (
    ROBOT,
    fingertip_clearance,
    ground_loads,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _airborne(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Use the summed floor load across the hand, including the proximal links."""
    return ground_loads(env.scene["ground_contact"].data.force_matrix_w.torch).sum(dim=1) < 0.05


def launch(
    env: ManagerBasedRLEnv, forward: float, yaw: float, progress: float, heading_only: bool = True
) -> torch.Tensor:
    """Drive upward at takeoff, then track forward and yaw speed through the flight window."""
    step, dt = env.episode_length_buf, env.step_dt
    data = env.scene["robot"].data
    heading = yaw_quat(data.root_quat_w.torch)
    velocity = (
        quat_apply_inverse(heading, data.root_link_lin_vel_w.torch) if heading_only else data.root_link_lin_vel_b.torch
    )
    spin = data.root_link_ang_vel_b.torch[:, 2]
    lift = data.root_link_lin_vel_w.torch[:, 2].clamp(-1.0, 1.4)
    # At 50 Hz the trained windows are steps 26–32 and 28–41, including both endpoints.
    rising = (step >= round(0.52 / dt)) & (step <= round(0.64 / dt))
    active = (step >= round(0.56 / dt)) & (step <= round(0.82 / dt))
    error = (velocity[:, 0] - forward * active).square() + velocity[:, 1].square()
    error = error + 0.012 * (spin - yaw * active).square()
    reward = rising * lift - error.clamp(max=3.0)
    if forward and progress:
        # A rotating mount can move ahead of the fingers without advancing the whole hand.
        mass = data.body_mass.torch.unsqueeze(-1)
        velocity_w = (data.body_com_lin_vel_w.torch * mass).sum(dim=1) / mass.sum(dim=1)
        speed = quat_apply_inverse(heading, velocity_w)[:, 0]
        airborne = _airborne(env)
        reward = reward + progress * active * airborne * (speed / forward).clamp(-1.0, 1.0)
    return reward


def flight(env: ManagerBasedRLEnv, stance_height: float, require_flight: bool = True) -> torch.Tensor:
    """Reward fingertip clearance during flight. Optionally shape the initial push with mount height."""
    step, dt = env.episode_length_buf, env.step_dt
    z = base_pos_z(env, ROBOT).squeeze(-1)
    rise = ((z - stance_height) / 0.10).clamp(-0.5, 1.2)
    clearance = (fingertip_clearance(env).amin(dim=1) / 0.06).clamp(0.0, 1.0)
    airborne = _airborne(env)
    if require_flight:
        rise = airborne * rise.clamp_min(0.0)
    return ((step > round(0.60 / dt)) & (step < round(0.88 / dt))) * (rise + airborne * (0.15 + clearance))
