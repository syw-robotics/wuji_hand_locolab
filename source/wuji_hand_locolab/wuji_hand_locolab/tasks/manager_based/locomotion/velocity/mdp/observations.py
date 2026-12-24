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


def root_clearance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Height of the root link origin above the environment origin [m], shape (num_envs, 1)."""
    return env.scene[asset_cfg.name].data.root_link_pos_w.torch[:, 2:] - env.scene.env_origins[:, 2:]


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


def _cross_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def support_margin(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    support_radius: float,
    pairs: torch.Tensor,
    asset_cfg: SceneEntityCfg = ROBOT,
    sites_name: str = "sites",
) -> torch.Tensor:
    """Signed distance from the hand's center of mass to the edge of its support region [m], positive inside.

    All points are projected onto the ground plane. Three or more tips in contact support their convex hull, two
    support everything within ``support_radius`` [m] of the segment between them, and one everything within that
    radius. Without contact, the margin is ``-support_radius``. Beyond a corner of the hull, the distance is taken to
    an edge line and understates the true one.

    ``pairs`` lists each pair of tip indices once, shape (2, num_pairs). The result has shape (num_envs, 1).
    """
    data = env.scene[asset_cfg.name].data
    points = env.scene[sites_name].data.target_pos_w.torch[..., :2]
    contact = fingertip_contact(env, sensor_cfg) > 0
    mass = data.body_mass.torch.unsqueeze(-1)
    com = ((data.body_com_pos_w.torch * mass).sum(dim=1) / mass.sum(dim=1))[:, :2]

    count = contact.sum(dim=-1)
    centroid = (points * contact.unsqueeze(-1)).sum(dim=1) / count.clamp(min=1).unsqueeze(-1)
    i, j = pairs.unbind()
    start = points[:, i]
    edge = points[:, j] - start
    edge_len = edge.norm(dim=-1).clamp(min=1.0e-6)
    orient = torch.where(_cross_2d(edge, centroid.unsqueeze(1) - start) >= 0.0, 1.0, -1.0)
    side = _cross_2d(edge.unsqueeze(2), points.unsqueeze(1) - start.unsqueeze(2)) * orient.unsqueeze(-1)
    both = contact[:, i] & contact[:, j]
    hull = both & torch.where(contact.unsqueeze(1), side >= -1.0e-6, True).all(dim=-1) & (edge_len > 1.0e-5)
    polygon_margin = (_cross_2d(edge, com.unsqueeze(1) - start) * orient / edge_len).masked_fill(~hull, torch.inf)

    t = ((com.unsqueeze(1) - start) * edge).sum(dim=-1) / edge.square().sum(dim=-1).clamp(min=1.0e-8)
    closest = start + t.clamp(0.0, 1.0).unsqueeze(-1) * edge
    segment_dist = (com.unsqueeze(1) - closest).norm(dim=-1).masked_fill(~both, torch.inf).amin(dim=1)
    degenerate = torch.where(count == 2, support_radius - segment_dist, support_radius - (com - centroid).norm(dim=-1))
    degenerate = torch.where(count > 0, degenerate, torch.full_like(degenerate, -support_radius))
    margin = torch.where((count >= 3) & hull.any(dim=1), polygon_margin.amin(dim=1), degenerate)
    return margin.unsqueeze(-1)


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
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

    def _joint_pos(self) -> torch.Tensor:
        return self._env.scene[self.asset_cfg.name].data.joint_pos.torch[:, self.asset_cfg.joint_ids]

    def reset(self, env_ids=None) -> None:
        """Start the next difference at the new reset pose with zero velocity."""
        index_fill_(self._fresh, env_ids, True)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, lowpass_cutoff_hz: float) -> torch.Tensor:
        """Update the estimate at most once per control step and return angular velocities in rad/s."""
        q = self._joint_pos()
        fresh = self._fresh.unsqueeze(1)
        prev = torch.where(fresh, q, self._prev)
        vel = torch.where(fresh, 0.0, self._vel)
        vel = self._alpha * (q - prev) / env.step_dt + (1.0 - self._alpha) * vel
        due = fresh | (self._step != env.episode_length_buf).unsqueeze(1)
        self._vel.copy_(torch.where(due, vel, self._vel))
        self._prev.copy_(torch.where(due, q, self._prev))
        self._step.copy_(env.episode_length_buf)
        self._fresh.zero_()
        return self._vel
