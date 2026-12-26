# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Reward terms for fingertip locomotion.

Penalties return nonnegative costs and need negative weights. Exponential kernels fall to 1/e where the error equals
``std``. A ``time_constant`` [s] belongs to a first-order low-pass filter updated once per control step.

Per-tip terms implemented as classes size their buffers from the length of ``sensor_cfg.body_names``, so list every
tip by name instead of using a pattern.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import base_pos_z, flat_orientation_l2, joint_pos_rel
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import wrap_to_pi

from .observations import (
    ROBOT,
    fingertip_clearance,
    fingertip_contact,
    fingertip_velocity_xy,
    ground_loads,
    root_link_lin_vel_b,
    support_margin,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def track_planar_velocity(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Reward tracking of the commanded planar velocity in the root frame [m/s] using an exponential kernel.

    This measures the root link origin, while Isaac Lab's ``track_lin_vel_xy_exp`` uses the center of mass of the root
    link.
    """
    command = env.command_manager.get_command(command_name)
    # Match the measured palm origin. The stock linear tracker measures the COM instead.
    velocity = root_link_lin_vel_b(env, asset_cfg)
    return torch.exp(-(command[:, :2] - velocity[:, :2]).square().sum(dim=1) / std**2)


def stance_height(
    env: ManagerBasedRLEnv, target_height: float, std: float, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Reward a root height near ``target_height`` above the flat ground [m] using an exponential kernel."""
    return torch.exp(-((base_pos_z(env, asset_cfg).squeeze(-1) - target_height) / std).square())


def upright(env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Reward a level root using an exponential kernel on the sine of its tilt.

    An upside-down root scores as high as an upright one.
    """
    return torch.exp(-flat_orientation_l2(env, asset_cfg) / std**2)


class ComOverSupport(ManagerTermBase):
    """Reward a center of mass above the supporting tips, as a sigmoid of :func:`support_margin`.

    The reward is 0.5 at the edge of the support region. ``scale`` [m] sets how quickly it approaches 1 inside and 0
    outside.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = len(cfg.params["sensor_cfg"].body_names)
        self.pairs = torch.triu_indices(n, n, offset=1, device=env.device)

    def __call__(
        self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, support_radius: float, scale: float
    ) -> torch.Tensor:
        """Map the signed support margin to a score of 0.5 at the boundary."""
        margin = support_margin(env, sensor_cfg, support_radius, self.pairs)
        return torch.sigmoid(margin.squeeze(-1) / scale)


def excess_swing_tips(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_swing_tips: int) -> torch.Tensor:
    """Penalize each tip out of contact beyond the first ``max_swing_tips``."""
    swing = (1.0 - fingertip_contact(env, sensor_cfg)).sum(dim=-1)
    return (swing - max_swing_tips).clamp(min=0.0)


def air_time_bonus(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    target_time: float,
    max_bonus_time: float,
    command_threshold: float,
    grace_steps: int,
) -> torch.Tensor:
    """Reward each touchdown by the air time beyond ``target_time`` [s], up to ``max_bonus_time`` [s].

    Shorter swings give a negative reward. A touchdown counts only after the first ``grace_steps`` control steps of an
    episode, and only if the commanded planar speed [m/s] plus absolute yaw rate [rad/s] exceeds
    ``command_threshold``.
    """
    sensor = env.scene[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    bonus = (sensor.data.last_air_time.torch[:, sensor_cfg.body_ids] - target_time).clamp(max=max_bonus_time)
    command = env.command_manager.get_command(command_name)
    moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
    return (bonus * first_contact).sum(dim=1) * moving * (env.episode_length_buf > grace_steps)


def swing_clearance(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, target_height: float, sites_name: str = "sites"
) -> torch.Tensor:
    """Penalize tips out of contact below ``target_height`` [m] by their squared shortfall [m^2]."""
    shortfall = (target_height - fingertip_clearance(env, sites_name)).clamp(min=0.0)
    return (shortfall.square() * (1.0 - fingertip_contact(env, sensor_cfg))).sum(dim=1)


def stance_slip(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, tip_cfg: SceneEntityCfg, sites_name: str = "sites"
) -> torch.Tensor:
    """Penalize horizontal sliding of the tips in contact by their squared speed [m^2/s^2].

    ``tip_cfg`` must select the distal links in the order of the markers.
    """
    tips = env.scene[sites_name].data.target_pos_w.torch
    velocity = fingertip_velocity_xy(env, tip_cfg, tips)
    return (velocity.square().sum(dim=-1) * fingertip_contact(env, sensor_cfg)).sum(dim=1)


def touchdown_force(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float, grace_steps: int
) -> torch.Tensor:
    """Penalize each touchdown by the square of its contact force above ``force_threshold`` [N].

    This reads the force at the control step that reports the touchdown and misses higher peaks between steps.
    Touchdowns in the first ``grace_steps`` control steps of an episode are ignored.
    """
    sensor = env.scene[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    force = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1)
    excess = (force - force_threshold).clamp(min=0.0)
    return (excess.square() * first_contact).sum(dim=1) * (env.episode_length_buf > grace_steps)


def posture(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
    """Reward selected joints near their default positions using an exponential kernel on the RMS error [rad]."""
    error = joint_pos_rel(env, asset_cfg)
    return torch.exp(-(error / std).square().mean(dim=1))


class SmoothedTwistTracking(ManagerTermBase):
    """Reward tracking of the commanded twist on average, forgiving oscillation within a gait cycle.

    The signed velocity error of the root link passes through a low-pass filter. Separate exponential kernels then
    score its planar [m/s] and yaw [rad/s] parts, for a total of at most 2. The filter restarts at zero error, so the
    reward is close to its maximum just after a reset.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.error = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None) -> None:
        """Clear accumulated tracking error for the selected environments."""
        index_fill_(self.error, env_ids, 0.0)

    def __call__(
        self, env: ManagerBasedRLEnv, command_name: str, planar_std: float, yaw_std: float, time_constant: float
    ) -> torch.Tensor:
        """Filter velocity errors before scoring translation and yaw separately."""
        data = env.scene["robot"].data
        velocity = torch.cat((data.root_link_lin_vel_b.torch[:, :2], data.root_link_ang_vel_b.torch[:, 2:3]), dim=1)
        residual = velocity - env.command_manager.get_command(command_name)
        return self._score(residual, planar_std, yaw_std, time_constant)

    def _score(self, residual: torch.Tensor, planar_std: float, yaw_std: float, time_constant: float) -> torch.Tensor:
        dt = self._env.step_dt
        self.error.lerp_(residual, dt / (time_constant + dt))
        translation = (self.error[:, :2] / planar_std).square().sum(dim=1)
        rotation = (self.error[:, 2] / yaw_std).square()
        return torch.exp(-translation) + torch.exp(-rotation)


class GroundTwistTracking(SmoothedTwistTracking):
    """Reward tracking of the commanded twist as measured by motion over the ground.

    Changes in root position and heading between control steps replace the velocities of the parent class.
    Displacement is expressed in the mean heading of the two samples, so the vertical motion of a tilted hand does not
    leak into the planar error. The first sample after a reset counts as zero error.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.last = torch.zeros(env.num_envs, 3, device=env.device)
        self.valid = torch.zeros(env.num_envs, 1, device=env.device)

    def reset(self, env_ids=None) -> None:
        """Invalidate the previous pose to exclude displacement across an episode boundary."""
        super().reset(env_ids)
        index_fill_(self.last, env_ids, 0.0)
        index_fill_(self.valid, env_ids, 0.0)

    def __call__(
        self, env: ManagerBasedRLEnv, command_name: str, planar_std: float, yaw_std: float, time_constant: float
    ) -> torch.Tensor:
        """Measure planar displacement in the heading frame halfway between the two samples."""
        robot = env.scene["robot"].data
        pose = torch.cat((robot.root_link_pos_w.torch[:, :2], robot.heading_w.torch[:, None]), dim=1)
        dx, dy, turn = (pose - self.last).unbind(dim=1)
        yaw = wrap_to_pi(turn)
        mid = self.last[:, 2] + 0.5 * yaw
        c, s = mid.cos(), mid.sin()
        delta = torch.stack((c * dx + s * dy, c * dy - s * dx, yaw), dim=1)
        residual = delta / env.step_dt - env.command_manager.get_command(command_name)
        score = self._score(residual * self.valid, planar_std, yaw_std, time_constant)
        self.last.copy_(pose)
        self.valid.fill_(1.0)
        return score


class FingertipSteps(ManagerTermBase):
    """Penalize contact chatter and dragging, while complete swings stay free.

    A touchdown costs up to 1. It is free if the swing lasted ``min_time`` [s] and peaked ``min_lift`` [m] above the
    higher of its liftoff and landing points. Horizontal motion costs the squared ratio of marker speed to
    ``floor_speed`` [m/s], at most 4 per tip. This cost fades to zero as a swinging tip rises by ``min_lift`` above
    its liftoff point.

    A tip becomes loaded above 0.1 N of ground load and unloaded at 0.05 N or less. It costs nothing before its first
    ground contact in an episode.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        count = len(cfg.params["sensor_cfg"].body_names)
        self.previous = torch.zeros(env.num_envs, count, 3, device=env.device)
        self.reference = torch.zeros_like(self.previous[..., 0])
        self.peak = torch.zeros_like(self.reference)
        # Negative until the first loaded sample. Zero means stance.
        self.air = torch.full_like(self.reference, -1.0)

    def reset(self, env_ids=None) -> None:
        """Discard incomplete swings from the previous episode."""
        for value in (self.previous, self.reference, self.peak):
            index_fill_(value, env_ids, 0.0)
        index_fill_(self.air, env_ids, -1.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        min_time: float,
        min_lift: float,
        floor_speed: float,
        sites_name: str = "sites",
    ) -> torch.Tensor:
        """Accumulate air time and return the summed tap and drag costs."""
        forces = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
        load = ground_loads(forces)
        # Hysteresis prevents a lightly loaded fingertip toggling around a single threshold.
        loaded = (load > 0.1) | ((self.air == 0) & (load > 0.05))
        sites = env.scene[sites_name].data.target_pos_w.torch
        z = sites[..., 2]
        landing = (self.air > 0) & loaded
        lift = self.peak - torch.maximum(self.reference, z)
        quality = torch.minimum(self.air / min_time, lift / min_lift).clamp(0.0, 1.0)
        taps = landing * (1.0 - quality)

        # Measure motion between control samples, even across a momentary loss of contact.
        delta = sites[..., :2] - self.previous[..., :2]
        speed_sq = delta.square().sum(dim=-1) / (env.step_dt * floor_speed) ** 2
        rise = (z - self.reference).clamp(min=0)
        near = torch.where(loaded, 1.0, (1.0 - rise / min_lift).clamp(min=0))
        drag = near * (self.air >= 0) * speed_sq.clamp(max=4.0)

        self.previous.copy_(sites)
        self.reference.copy_(torch.where(loaded, z, self.reference))
        self.peak.copy_(torch.where(loaded, z, torch.maximum(self.peak, z)))
        self.air.copy_(torch.where(loaded, 0.0, self.air + env.step_dt * (self.air >= 0)))
        return (taps + drag).sum(dim=1)


class JointJerk(ManagerTermBase):
    """Penalize joint jerk, the third difference of the actual joint positions at the control rate.

    The cost is the mean square over all joints in units of ``scale`` [rad/s^3], at most 10. The first three samples
    after a reset are free, because a third difference needs four.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.position = torch.zeros_like(env.scene["robot"].data.joint_pos.torch)
        self.delta = torch.zeros_like(self.position)
        self.second = torch.zeros_like(self.position)
        self.samples = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        """Restart the joint history so a reset cannot introduce a jerk spike."""
        for value in (self.position, self.delta, self.second, self.samples):
            index_fill_(value, env_ids, 0.0)

    def __call__(self, env: ManagerBasedRLEnv, scale: float) -> torch.Tensor:
        """Compute the scaled third difference of the measured joint positions."""
        q = env.scene["robot"].data.joint_pos.torch
        delta = q - self.position
        second = delta - self.delta
        jerk = (second - self.second) / (scale * env.step_dt**3)
        penalty = jerk.square().mean(dim=1).clamp(max=10.0) * (self.samples >= 3)
        self.position.copy_(q)
        self.delta.copy_(delta)
        self.second.copy_(second)
        self.samples.add_(1.0)
        return penalty


def twist_error(env: ManagerBasedRLEnv, command_name: str, linear_scale: float, yaw_scale: float) -> torch.Tensor:
    """Penalize the instantaneous twist error of the root link in its own frame, including finger impacts.

    The cost adds the planar error divided by ``linear_scale`` [m/s] and the absolute yaw rate error divided by
    ``yaw_scale`` [rad/s], up to 12. The rollout metrics ``planar_mae_m_s`` and ``yaw_mae_rad_s`` average the same two
    errors.
    """
    data = env.scene["robot"].data
    command = env.command_manager.get_command(command_name)
    linear = data.root_link_lin_vel_b.torch[:, :2] - command[:, :2]
    yaw = data.root_link_ang_vel_b.torch[:, 2] - command[:, 2]
    return (linear.norm(dim=-1) / linear_scale + yaw.abs() / yaw_scale).clamp(max=12.0)


class FingerParticipation(ManagerTermBase):
    """Reward every digit for both carrying load and lifting off, including the least active one.

    A digit supports above ``min_load`` [N] and is released at 0.1 N or less, if two consecutive control steps agree.
    Low-pass filters turn both states into fractions of time. A digit scores its support fraction divided by
    ``min_support`` or its release fraction divided by ``min_release``, whichever is smaller, up to 1. The reward adds
    the mean and the minimum over digits.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        count = len(cfg.params["sensor_cfg"].body_names)
        self.support = torch.zeros(env.num_envs, count, device=env.device)
        self.swing = torch.zeros_like(self.support)
        self.previous = torch.zeros_like(self.support)

    def reset(self, env_ids=None) -> None:
        """Clear the load, release and contact histories."""
        for value in (self.support, self.swing, self.previous):
            index_fill_(value, env_ids, 0.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        min_load: float,
        time_constant: float,
        min_support: float,
        min_release: float,
    ) -> torch.Tensor:
        """Combine average and minimum scores for loading and releasing each finger."""
        matrix = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
        load = ground_loads(matrix)
        # Single-sample impulses cannot establish support. Light grazing does not count as a swing.
        supporting = (load > min_load) & (self.previous > min_load)
        released = (load <= 0.1) & (self.previous <= 0.1)
        alpha = env.step_dt / (time_constant + env.step_dt)
        self.support.lerp_(supporting.float(), alpha)
        self.swing.lerp_(released.float(), alpha)
        self.previous.copy_(load)
        duty = torch.minimum(self.support / min_support, self.swing / min_release).clamp(max=1.0)
        return duty.mean(dim=1) + duty.amin(dim=1)


def tip_hover(env: ManagerBasedRLEnv, free_height: float, sites_name: str = "sites") -> torch.Tensor:
    """Penalize tip markers more than ``free_height`` [m] above the environment origin.

    Each tip costs 1 per 2 cm of excess, up to 4. The highest tip counts twice.
    """
    excess = (fingertip_clearance(env, sites_name) - free_height).clamp(0.0, 0.08) / 0.02
    return excess.sum(dim=1) + excess.amax(dim=1)


class WeakestSupport(ManagerTermBase):
    """Reward sustained ground load on every digit, including the one that carries the least.

    Loads are capped at 2 N, so that a brief hard strike cannot cover a long swing, and then low-pass filtered. A
    digit scores its filtered load divided by ``target`` [N], up to 1. The reward adds the mean and the minimum over
    digits.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.load = torch.zeros(env.num_envs, len(cfg.params["sensor_cfg"].body_names), device=env.device)

    def reset(self, env_ids=None) -> None:
        """Clear the filtered fingertip loads."""
        index_fill_(self.load, env_ids, 0.0)

    def __call__(
        self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, time_constant: float, target: float
    ) -> torch.Tensor:
        """Score filtered fingertip loads, giving extra weight to the least loaded finger."""
        forces = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
        # Cap impulses. A brief hard strike must not cover a long swing.
        load = ground_loads(forces).clamp(max=2.0)
        self.load.lerp_(load, env.step_dt / (time_constant + env.step_dt))
        score = (self.load / target).clamp(max=1.0)
        return score.mean(dim=1) + score.amin(dim=1)


class FiveFingerSupport(ManagerTermBase):
    """Reward regular ground support from each digit while moving, and from all of them at once while standing.

    A digit is supported if its ground load exceeds ``min_load`` [N] in two consecutive control steps. While moving,
    it scores its low-pass filtered support fraction divided by ``target_duty``, up to 1, and the reward adds the mean
    and the minimum over digits. A digit left unsupported for longer than ``swing_time`` [s] incurs a penalty that
    grows until three times that duration and can make the reward negative. Swing height is not considered.

    While standing, the reward is the fraction of supported digits, plus 1 if all are supported. Standing means that
    no component of the twist command exceeds 1e-5 in magnitude. A change between moving and standing clears the
    history.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        size = len(cfg.params["sensor_cfg"].body_names)
        self.previous = torch.zeros(env.num_envs, size, device=env.device)
        self.unloaded = torch.zeros_like(self.previous)
        self.duty = torch.zeros_like(self.previous)
        self.moving = torch.zeros(env.num_envs, 1, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None) -> None:
        """Clear support history, time off the ground and movement state."""
        for value in (self.previous, self.unloaded, self.duty, self.moving):
            index_fill_(value, env_ids, 0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        min_load: float,
        target_duty: float,
        swing_time: float,
        time_constant: float,
    ) -> torch.Tensor:
        """Update load history and select the moving or standing score from the commanded twist."""
        force = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
        load = ground_loads(force)
        moving = (env.command_manager.get_command(command_name).abs() > 1.0e-5).any(dim=1, keepdim=True)
        changed = moving != self.moving
        supported = (load > min_load) & (self.previous > min_load) & ~changed
        # An isolated tap cannot reset a long swing or count as sustained support.
        self.unloaded.copy_(torch.where(changed | supported, 0.0, self.unloaded + env.step_dt))
        self.duty.masked_fill_(changed, 0.0)
        self.duty.lerp_(supported.float(), env.step_dt / (env.step_dt + time_constant))
        self.previous.copy_(load)
        self.moving.copy_(moving)
        score = (self.duty / target_duty).clamp(max=1.0)
        overdue = ((self.unloaded - swing_time) / swing_time).clamp(0.0, 2.0)
        gait = score.mean(1) + score.amin(1) - 0.6 * overdue.sum(1) - 0.4 * overdue.amax(1)
        stance = supported.float().mean(1) + supported.all(1).float()
        return torch.where(moving[:, 0], gait, stance)


def forward_speed(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, speed: float) -> torch.Tensor:
    """Cap forward credit at target speed and charge the full cost of backing up."""
    velocity = env.scene[asset_cfg.name].data.root_lin_vel_w.torch
    return (velocity[:, 0].clamp(max=speed) - velocity[:, 1].abs().clamp(max=speed)) / speed
