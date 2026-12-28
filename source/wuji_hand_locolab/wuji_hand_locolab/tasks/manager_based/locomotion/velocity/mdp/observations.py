# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Observations for fingertip locomotion, with the contact geometry shared by rewards and terminations.

Fingertip tensors follow the SDK order from thumb to pinky, and every ``SceneEntityCfg`` that selects tips must
preserve it. Heights are measured from the environment origin, which assumes flat ground at that level.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import scale_transform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

ROBOT = SceneEntityCfg("robot")


def root_link_lin_vel_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Linear velocity of the root link origin in the root frame [m/s].

    Isaac Lab's ``base_lin_vel`` uses the center of mass of the root link instead.
    """
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b.torch


def ground_loads(force_matrix: torch.Tensor) -> torch.Tensor:
    """Ground load on each body [N], the sum of contact force magnitudes over the filtered ground shapes.

    Opposing forces from separate shapes therefore do not cancel. ``force_matrix`` has shape (..., num_shapes, 3).
    """
    loads = force_matrix.norm(dim=-1)
    return loads.squeeze(-1) if loads.shape[-1] == 1 else loads.sum(dim=-1)


def fingertip_velocity_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sites: torch.Tensor) -> torch.Tensor:
    """Horizontal velocity of the tip markers in the world frame [m/s], including the effect of link rotation.

    ``sites`` holds the marker positions in the world frame, shape (num_envs, num_tips, 3), in the body order of
    ``asset_cfg``.
    """
    data = env.scene[asset_cfg.name].data
    vel = data.body_link_vel_w.torch[:, asset_cfg.body_ids]
    offset = sites - data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    return (vel[..., :3] + torch.cross(vel[..., 3:], offset, dim=-1))[..., :2]


def fingertip_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Contact flag of each tip, 1.0 under any nonzero net force.

    The net force includes contact with other fingers. Use :func:`ground_loads` to measure ground support alone.
    """
    forces = env.scene[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    return (forces.norm(dim=-1) > 0.0).float()


def fingertip_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Time since each tip was last in contact [s], zero during contact."""
    return env.scene[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]


def fingertip_clearance(env: ManagerBasedRLEnv, sites_name: str = "sites") -> torch.Tensor:
    """Height of each tip marker above the environment origin [m].

    A marker can stay above zero while the finger pad rests on the ground.
    """
    return env.scene[sites_name].data.target_pos_w.torch[..., 2] - env.scene.env_origins[:, 2:]


def fingertip_pos_b(env: ManagerBasedRLEnv, sites_name: str = "sites") -> torch.Tensor:
    """Tip marker positions in the frame of the floating mount [m], flattened to (num_envs, 3 * num_tips)."""
    return env.scene[sites_name].data.target_pos_source.torch.flatten(1)


def center_of_mass(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """World position of the entire hand's center of mass, including randomized link masses."""
    data = env.scene[asset_cfg.name].data
    mass = data.body_mass.torch.unsqueeze(-1)
    return (data.body_com_pos_w.torch * mass).sum(dim=1) / mass.sum(dim=1)


def encoder_joint_pos_normalized(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Encoder joint positions, with the soft joint limits mapped to [-1, 1] and values beyond them clipped.

    Encoder bias is part of the reading. Noise configured on the term is added after clipping, so it can exceed the
    range. The action term must provide ``encoder_bias``, as ``StanceJointPositionAction`` does.
    """
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    measured = asset.data.joint_pos.torch[:, ids] + asset.encoder_bias[:, ids]
    limits = asset.data.soft_joint_pos_limits.torch[:, ids]
    return scale_transform(measured, limits[..., 0], limits[..., 1]).clamp_(-1.0, 1.0)


class JointVelFiniteDifference(ManagerTermBase):
    """Joint velocity [rad/s] estimated from the change in position between control steps.

    A first-order low-pass filter with a cutoff of ``lowpass_cutoff_hz`` smooths the estimate. The first sample after
    a reset is zero, and repeated calls within one control step return the same value. Both parameters are read at
    construction, so later changes have no effect.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._alpha = env.step_dt / (env.step_dt + 1.0 / (2.0 * math.pi * float(cfg.params["lowpass_cutoff_hz"])))
        self._prev = self._joint_pos().clone()
        self._vel = torch.zeros_like(self._prev)
        # Episode step of the last update, or -1 before the first sample after a reset.
        self._step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

    def _joint_pos(self) -> torch.Tensor:
        return self._env.scene[self.asset_cfg.name].data.joint_pos.torch[:, self.asset_cfg.joint_ids]

    def reset(self, env_ids=None) -> None:
        """Start the next difference at the new reset pose with zero velocity."""
        index_fill_(self._step, env_ids, -1)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, lowpass_cutoff_hz: float) -> torch.Tensor:
        """Update the estimate at most once per control step and return angular velocities in rad/s."""
        q = self._joint_pos()
        vel = self._alpha * (q - self._prev) / env.step_dt + (1.0 - self._alpha) * self._vel
        vel = torch.where((self._step < 0).unsqueeze(1), 0.0, vel)
        due = (self._step != env.episode_length_buf).unsqueeze(1)
        self._vel.copy_(torch.where(due, vel, self._vel))
        self._prev.copy_(torch.where(due, q, self._prev))
        self._step.copy_(env.episode_length_buf)
        return self._vel
