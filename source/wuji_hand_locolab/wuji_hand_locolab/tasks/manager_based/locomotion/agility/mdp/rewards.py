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

from isaaclab.envs.mdp import base_height_l2
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul

from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.observations import (
    ROBOT,
    ground_loads,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import posture
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.terminations import palm_on_ground
from wuji_hand_locolab.utils.locomotion import LAND_S, TIP_CONTACT_N

from .observations import episode_time

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def flip_gravity(time: torch.Tensor, start_s: float, duration_s: float, axis: int) -> torch.Tensor:
    """Gravity direction in the root frame during the reference roll, shape (..., 3).

    The reference makes one full positive turn about body ``axis`` at constant speed, and stays upright before and
    after it.
    """
    angle = 2.0 * math.pi * ((time - start_s) / duration_s).clamp(0.0, 1.0)
    gravity = [torch.zeros_like(angle), torch.zeros_like(angle), -angle.cos()]
    gravity[1 - axis] = (2 * axis - 1) * angle.sin()
    return torch.stack(gravity, dim=-1)


class RollProgress(ManagerTermBase):
    """Signed progress through one roll [rad/s] using both angle measurements from the recorder.

    Credit is bounded by the target, the gravity angle and the accumulated body rotation.
    Pre-rotation cannot earn credit. A backward wind-up must be unwound before
    progress can accrue. Positive credit ends at touchdown.
    Reverse motion can still debit credit after landing. Inversion and axis alignment
    are separate objectives, so this term alone does not establish a successful roll.
    An ill-defined projection invalidates the roll until reset. Turning past the goal loses credit.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous = torch.zeros(env.num_envs, device=env.device)
        self.angle = torch.zeros_like(self.previous)
        self.body_angle = torch.zeros_like(self.previous)
        self.orientation = self.previous.new_zeros(env.num_envs, 4)
        self.credit = torch.zeros_like(self.previous)
        self.orientation[:, 3] = 1.0
        self.invalid = torch.zeros_like(self.previous, dtype=torch.bool)

    def reset(self, env_ids=None) -> None:
        """Seed both angles from the reset pose before the first controlled step."""
        for value in (self.angle, self.body_angle, self.credit, self.invalid):
            index_fill_(value, env_ids, 0)
        data = self._env.scene[self.cfg.params["asset_cfg"].name].data
        ids = slice(None) if env_ids is None else env_ids
        self.orientation[ids] = data.root_quat_w.torch[ids]
        self.previous[ids] = self._phase(data.projected_gravity_b.torch[ids], self.cfg.params["axis"])

    @staticmethod
    def _phase(gravity: torch.Tensor, axis: int) -> torch.Tensor:
        return torch.atan2((2 * axis - 1) * gravity[:, 1 - axis], -gravity[:, 2])

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        window_s: tuple[float, float],
        axis: int,
        settle_s: float = LAND_S,
        asset_cfg: SceneEntityCfg = ROBOT,
    ) -> torch.Tensor:
        """Accumulate the relative quaternion rotations in the previous body frame and unwrap gravity."""
        gravity = env.scene[asset_cfg.name].data.projected_gravity_b.torch
        phase = self._phase(gravity, axis)
        delta = phase - self.previous
        step = torch.atan2(delta.sin(), delta.cos())
        self.invalid.logical_or_(gravity[:, axis].abs() > 0.98)
        start, end = window_s
        time = episode_time(env)
        self.angle.add_(step)
        orientation = env.scene[asset_cfg.name].data.root_quat_w.torch
        relative = quat_mul(quat_conjugate(self.orientation), orientation)
        body_step = axis_angle_from_quat(relative)[:, axis]
        self.body_angle.add_(body_step)
        # At take-off discard positive head starts, but retain negative rotation.
        # Each angle is then bounded by both the full-episode and post-start displacement.
        at_start = env.episode_length_buf == round(start / env.step_dt)
        self.angle.masked_fill_(at_start & (self.angle > 0), 0.0)
        self.body_angle.masked_fill_(at_start & (self.body_angle > 0), 0.0)
        self.orientation.copy_(orientation)
        self.previous.copy_(phase)

        target = 2.0 * math.pi * ((time - start) / (end - start)).clamp(0.0, 1.0)
        # Both measurements have to approach one turn. A second turn gives the first one back.
        error = torch.maximum((self.angle - math.tau).abs(), (self.body_angle - math.tau).abs())
        progress = (math.tau - error).clamp(min=0.0).minimum(target).masked_fill(self.invalid, 0.0)
        progress = torch.where(time > settle_s, progress.minimum(self.credit), progress)
        rate = (progress - self.credit) / env.step_dt
        self.credit.copy_(progress)
        return rate


def flip_orientation(
    env: ManagerBasedRLEnv, start_s: float, duration_s: float, axis: int, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Penalize the squared distance between the gravity direction and its reference from :func:`flip_gravity`.

    The cost ranges from 0 to 4 and applies to the whole episode, so the hand must also be upright before and after
    the roll. Heading does not affect it.
    """
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b.torch
    return (gravity - flip_gravity(episode_time(env), start_s, duration_s, axis)).square().sum(dim=1)


def standing_height(
    env: ManagerBasedRLEnv, target_height: float, before_s: float, after_s: float, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Penalize the squared error in root height [m^2], except between ``before_s`` and ``after_s``."""
    time = episode_time(env)
    return base_height_l2(env, target_height, asset_cfg) * ((time < before_s) | (time > after_s))


def spin_after(env: ManagerBasedRLEnv, after_s: float, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the squared angular speed of the root after ``after_s`` [rad^2/s^2]."""
    rate = env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch.square().sum(dim=1)
    return rate * (episode_time(env) > after_s)


def planar_speed_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Penalize the squared horizontal speed of the root link in the world frame [m^2/s^2]."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_w.torch[:, :2].square().sum(dim=1)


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
    contact = ground_loads(env.scene[sensor_name].data.force_matrix_w.torch) > TIP_CONTACT_N
    standing = (episode_time(env) >= after_s) & (upright_alignment(env) > min_upright) & ~palm_on_ground(env)
    return standing * contact.float().sum(dim=1).clamp(max=float(target_tips)) / target_tips
