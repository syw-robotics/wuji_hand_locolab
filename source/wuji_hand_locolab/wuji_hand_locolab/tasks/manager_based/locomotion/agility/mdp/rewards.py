# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Reward terms for ground rolls and self-righting.

``axis`` is the body axis of the roll, 0 (x) for a side roll and 1 (y) for a forward roll. Parameters ending in ``_s``
are durations or times since the last reset [s]. Penalties return nonnegative costs and need negative weights.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import base_pos_z
from isaaclab.managers import SceneEntityCfg

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.observations import (
    ROBOT,
    fingertip_clearance,
    ground_loads,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import posture
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.terminations import palm_on_ground

from .observations import episode_time

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def flip_gravity(time: torch.Tensor, start_s: float, duration_s: float, axis: int) -> torch.Tensor:
    """Gravity direction in the root frame during the reference roll, shape (..., 3).

    The reference makes one full positive turn about body ``axis`` at constant speed, and stays upright before and
    after it.
    """
    angle = 2.0 * math.pi * ((time - start_s) / duration_s).clamp(0.0, 1.0)
    gravity = [torch.zeros_like(angle), torch.zeros_like(angle), -angle.cos()]
    gravity[1 - axis] = (2 * axis - 1) * angle.sin()
    return torch.stack(gravity, dim=-1)


def flip_rate(
    env: ManagerBasedRLEnv, window_s: tuple[float, float], max_rate: float, axis: int, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Reward the angular velocity about the roll axis inside ``window_s``, limited to ``max_rate`` [rad/s].

    Rolling backward gives a negative reward. The reward shrinks as the roll axis tilts, down to zero when it is
    vertical.
    """
    time, data = episode_time(env), env.scene[asset_cfg.name].data
    rate = data.root_link_ang_vel_b.torch[:, axis].clamp(-max_rate, max_rate)
    level = 1.0 - data.projected_gravity_b.torch[:, axis].square()
    return rate * level * ((time > window_s[0]) & (time < window_s[1]))


def yaw_rate_abs(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the absolute angular velocity about the z-axis of the root [rad/s]."""
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch[:, 2].abs()


def flip_orientation(
    env: ManagerBasedRLEnv, start_s: float, duration_s: float, axis: int, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Penalize the squared distance between the gravity direction and its reference from :func:`flip_gravity`.

    The cost ranges from 0 to 4 and applies to the whole episode, so the hand must also be upright before and after
    the roll. Heading does not affect it.
    """
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b.torch
    return (gravity - flip_gravity(episode_time(env), start_s, duration_s, axis)).square().sum(dim=1)


def early_liftoff(env: ManagerBasedRLEnv, until_s: float, clearance: float, sites_name: str = "sites") -> torch.Tensor:
    """Penalize tip markers above ``clearance`` [m] before ``until_s`` by their summed excess [m]."""
    lifted = (fingertip_clearance(env, sites_name) - clearance).clamp(min=0.0).sum(dim=1)
    return lifted * (episode_time(env) < until_s)


def standing_height(
    env: ManagerBasedRLEnv, target_height: float, before_s: float, after_s: float, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Penalize the squared error in root height [m^2], except between ``before_s`` and ``after_s``."""
    time = episode_time(env)
    error = (target_height - base_pos_z(env, asset_cfg).squeeze(-1)).square()
    return error * ((time < before_s) | (time > after_s))


def axis_gravity(env: ManagerBasedRLEnv, axis: int, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize a tilted roll axis by the squared sine of its angle to the horizontal plane."""
    return env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, axis].square()


def palm_touch(
    env: ManagerBasedRLEnv, before_s: float, after_s: float, sensor_name: str = "palm_contact"
) -> torch.Tensor:
    """Penalize ground contact of the palm, except between ``before_s`` and ``after_s``."""
    time = episode_time(env)
    return (palm_on_ground(env, sensor_name) & ((time < before_s) | (time > after_s))).float()


def spin_after(env: ManagerBasedRLEnv, after_s: float, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the squared angular speed of the root after ``after_s`` [rad^2/s^2]."""
    rate = env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch.square().sum(dim=1)
    return rate * (episode_time(env) > after_s)


def planar_speed_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the squared horizontal speed of the root link in the world frame [m^2/s^2]."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_w.torch[:, :2].square().sum(dim=1)


def cross_rate_l2(env: ManagerBasedRLEnv, axis: int, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the squared angular velocity about the body x- or y-axis that is not the roll axis [rad^2/s^2]."""
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch[:, 1 - axis].square()


def landing_pose(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float, after_s: float) -> torch.Tensor:
    """Reward joints near their default positions after ``after_s``, see :func:`posture`."""
    return posture(env, asset_cfg, std) * (episode_time(env) > after_s)


def upright_alignment(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Cosine of the root's tilt, 1 when upright and -1 when upside down."""
    return -env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, 2]


def recovered_support(
    env: ManagerBasedRLEnv,
    sensor_name: str = "fingertip_contact",
    after_s: float = 0.0,
    target_tips: int = 4,
    min_upright: float = 0.92,
) -> torch.Tensor:
    """Reward ground support from the tips once the hand has righted itself.

    The reward is the number of tips loaded above 0.05 N as a fraction of ``target_tips``, up to 1. It is zero before
    ``after_s``, when the tilt cosine falls below ``min_upright`` and while the palm touches the ground.
    """
    contact = ground_loads(env.scene[sensor_name].data.force_matrix_w.torch) > 0.05
    standing = (episode_time(env) >= after_s) & (upright_alignment(env) > min_upright) & ~palm_on_ground(env)
    return standing * contact.float().sum(dim=1).clamp(max=float(target_tips)) / target_tips


def roll_over_palm(
    env: ManagerBasedRLEnv, window_s: tuple[float, float], sensor_name: str = "palm_contact"
) -> torch.Tensor:
    """Reward turning upside down inside ``window_s``, so that rocking back before full inversion earns less.

    The reward grows from 0 when upright to 1 when upside down on the palm, or to 0.75 without palm contact.
    """
    time = episode_time(env)
    active = (time >= window_s[0]) & (time < window_s[1])
    inverted = (0.5 - 0.5 * upright_alignment(env)).square()
    return active * inverted * (0.75 + 0.25 * palm_on_ground(env, sensor_name))
