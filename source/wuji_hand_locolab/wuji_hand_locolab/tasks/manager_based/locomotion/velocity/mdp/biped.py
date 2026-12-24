# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Ground-filtered two-foot measurements and gait terms in the hand's SDK order.

The distal link of a walking finger and its sensor pad form one foot. A ``sensor_cfg`` for the feet must list the link
and pad of the first foot, then those of the second. The gait clock restarts at every reset and runs the feet half a
cycle apart. Keep ``period`` equal in the clock observation and the gait rewards.

Terms with a ``command_name`` return zero while standing, when the norm of the twist command is at most 0.03. That
norm mixes m/s and rad/s.
"""

from __future__ import annotations

import torch

from isaaclab.envs.mdp import current_time_s
from isaaclab.managers import SceneEntityCfg

from locolab.tasks.manager_based.locomotion.velocity.mdp.observations import gait_phase

from .observations import fingertip_velocity_xy, ground_loads


def check_mount(env, env_ids: torch.Tensor | None) -> None:
    """Require a free mount and configure MJWarp warnings before two-finger walking."""
    if env.scene["robot"].is_fixed_base:
        raise RuntimeError("Two-finger walking requires the floating Hand2 asset.")
    from .events import configure_solver_warnings

    configure_solver_warnings(env)


def _walking(env, command_name: str) -> torch.Tensor:
    return env.command_manager.get_command(command_name).norm(dim=-1) > 0.03


def _feet_phase(env, period: float) -> torch.Tensor:
    phase = (current_time_s(env).squeeze(-1) / period) % 1.0
    return torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)


def _foot_sites(env, tip_indices: tuple[int, int]) -> torch.Tensor:
    sites = env.scene["sites"].data.target_pos_w.torch
    first, second = tip_indices
    # Both supported pairs are adjacent in SDK order. Slicing returns a view.
    if second == first + 1:
        return sites[:, first : second + 1]
    return torch.stack((sites[:, first], sites[:, second]), dim=1)


def walking_clock(env, period: float, command_name: str) -> torch.Tensor:
    """Sine and cosine of the gait phase for a cycle of ``period`` [s], both zero while standing."""
    return gait_phase(env, period) * _walking(env, command_name)[:, None]


def foot_forces(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Ground load on each foot [N], shape (num_envs, 2)."""
    # Each foot is the distal phalanx and its fixed sensor pad. Only ground forces count.
    forces = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
    return ground_loads(forces).reshape(env.num_envs, 2, 2).sum(dim=-1)


def other_load(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Peak over the sensor history of the total ground load on the selected bodies [N].

    A history that spans the control step also catches touches between policy samples.
    """
    forces = env.scene[sensor_cfg.name].data.force_matrix_w_history.torch[:, :, sensor_cfg.body_ids]
    return forces.norm(dim=-1).sum(dim=(2, 3)).amax(dim=1)


def nonfoot_ground(env, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Terminate when the ground load on the selected non-foot bodies peaks above ``threshold`` [N]."""
    return other_load(env, sensor_cfg) > threshold


def clock_match(env, sensor_cfg: SceneEntityCfg, period: float, stance: float, command_name: str) -> torch.Tensor:
    """Reward each foot whose contact state matches the gait clock, up to 2.

    ``stance`` is the fraction of the ``period`` [s] that each foot spends on the ground. Values above 0.5 include
    double support. A foot is in contact above 0.1 N.
    """
    expected = _feet_phase(env, period) < stance
    contact = foot_forces(env, sensor_cfg) > 0.1
    walking = _walking(env, command_name)
    return (contact == expected).float().sum(dim=-1) * walking


def step_height(
    env,
    tip_indices: tuple[int, int],
    period: float,
    height: float,
    stance: float,
    command_name: str,
    stance_height: float = 0.0,
    smooth: bool = False,
) -> torch.Tensor:
    """Penalize both feet for leaving the height profile of the gait clock, as their summed error [m].

    The tip markers should stay at ``stance_height`` during stance and follow an arc that peaks at ``height`` in
    mid-swing, both measured from the environment origin [m]. ``smooth`` squares the arc, so that the target leaves
    and meets the ground without vertical velocity. ``tip_indices`` selects the walking fingers in SDK order, with the
    thumb at 0.
    """
    feet_phase = _feet_phase(env, period)
    swing = ((feet_phase - stance) / (1.0 - stance)).clamp(0.0, 1.0)
    # Keep the marker above the floor when the finger pad rests on it.
    # Squaring the arc gives zero vertical velocity at liftoff and touchdown.
    arc = 4.0 * swing * (1.0 - swing)
    target = stance_height + (height - stance_height) * (arc.square() if smooth else arc)
    z = _foot_sites(env, tip_indices)[..., 2] - env.scene.env_origins[:, 2:]
    moving = _walking(env, command_name)
    return (z - target).abs().sum(dim=1) * moving


def foot_motion(
    env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, tip_indices: tuple[int, int]
) -> torch.Tensor:
    """Penalize horizontal slip of the feet in contact by their summed speed [m/s].

    A foot is in contact above 0.1 N. ``asset_cfg`` must select the distal links in the order of ``tip_indices``.
    """
    slip = fingertip_velocity_xy(env, asset_cfg, _foot_sites(env, tip_indices))
    return (slip.norm(dim=-1) * (foot_forces(env, sensor_cfg) > 0.1)).sum(dim=-1)


def landing_load(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize ground load above 8 N on each foot [N], at every control step rather than only at touchdown."""
    return (foot_forces(env, sensor_cfg) - 8.0).clamp(min=0.0).sum(dim=1)
