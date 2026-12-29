# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Reward terms for fingertip locomotion that LocoLab does not provide.

Penalties return nonnegative costs and need negative weights. Exponential kernels fall to 1/e where the error equals
``std``. A ``time_constant`` [s] belongs to a first-order low-pass filter updated once per control step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import base_pos_z, joint_pos_rel
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_

from wuji_hand_locolab.utils.locomotion import STANDING_EPS

from .observations import ROBOT, ground_loads

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def stance_height(
    env: ManagerBasedRLEnv, target_height: float, std: float, asset_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """Reward a root height near ``target_height`` above the flat ground [m] using an exponential kernel."""
    return torch.exp(-((base_pos_z(env, asset_cfg).squeeze(-1) - target_height) / std).square())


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
        dt = env.step_dt
        self.error.lerp_(residual, dt / (time_constant + dt))
        translation = (self.error[:, :2] / planar_std).square().sum(dim=1)
        rotation = (self.error[:, 2] / yaw_std).square()
        return torch.exp(-translation) + torch.exp(-rotation)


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


class FiveFingerSupport(ManagerTermBase):
    """Reward regular ground support from each digit while moving, and from all of them at once while standing.

    A digit is supported if its ground load exceeds ``min_load`` [N] in two consecutive control steps. While moving,
    it scores its low-pass filtered support fraction divided by ``target_duty``, up to 1, then blends the mean with the
    least supported digit. Swing timing and height are left to the policy.

    While standing, the reward is 1 if all digits are supported and 0 otherwise. Standing means that no component of
    the twist command exceeds 1e-5 in magnitude. A change between moving and standing clears the history.

    List every tip by name in ``sensor_cfg``, because the length of ``body_names`` sizes the buffers.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.params.get("weakest_weight", 0.0) <= 1.0:
            raise ValueError("weakest_weight must be in [0, 1].")
        self.duty = torch.zeros(env.num_envs, len(cfg.params["sensor_cfg"].body_names), device=env.device)
        self.loaded = torch.zeros_like(self.duty, dtype=torch.bool)
        self.moving = torch.zeros(env.num_envs, 1, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None) -> None:
        """Clear the support history and movement state."""
        for value in (self.duty, self.loaded, self.moving):
            index_fill_(value, env_ids, 0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        min_load: float,
        target_duty: float,
        time_constant: float,
        weakest_weight: float = 0.0,
    ) -> torch.Tensor:
        """Update the load history and select the moving or standing score from the commanded twist."""
        force = env.scene[sensor_cfg.name].data.force_matrix_w.torch[:, sensor_cfg.body_ids]
        loaded = ground_loads(force) > min_load
        moving = (env.command_manager.get_command(command_name).abs() > STANDING_EPS).any(dim=1, keepdim=True)
        changed = moving != self.moving
        # An isolated tap cannot count as support.
        supported = loaded & self.loaded & ~changed
        self.duty.masked_fill_(changed, 0.0)
        self.duty.lerp_(supported.float(), env.step_dt / (time_constant + env.step_dt))
        self.loaded.copy_(loaded)
        self.moving.copy_(moving)
        scores = (self.duty / target_duty).clamp(max=1.0)
        gait = scores.mean(dim=1)
        if weakest_weight:
            gait = torch.lerp(gait, scores.amin(dim=1), weakest_weight)
        return torch.where(moving[:, 0], gait, supported.all(dim=1).float())


def forward_speed(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, speed: float) -> torch.Tensor:
    """Cap forward credit at target speed and charge the full cost of backing up."""
    velocity = env.scene[asset_cfg.name].data.root_lin_vel_w.torch
    return (velocity[:, 0].clamp(max=speed) - velocity[:, 1].abs().clamp(max=speed)) / speed
