# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Terminations for falls, lost support and invalid simulation states."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_

from .observations import ROBOT, fingertip_contact, root_clearance

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg


def low_root(env: ManagerBasedRLEnv, minimum_height: float, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Terminate when the root link is less than ``minimum_height`` [m] above the environment origin."""
    return root_clearance(env, asset_cfg).squeeze(-1) < minimum_height


def palm_on_ground(env: ManagerBasedRLEnv, sensor_name: str = "palm_contact") -> torch.Tensor:
    """Detect ground contact on any body of the palm sensor, which must filter ground shapes."""
    # The sensor filters ground shapes, excluding palm-finger self contacts.
    forces = env.scene[sensor_name].data.force_matrix_w.torch
    return (forces.norm(dim=-1) > 0.0).any(dim=(1, 2))


class Unsupported(ManagerTermBase):
    """Terminate after ``max_steps`` consecutive control steps with fewer than ``min_stance_tips`` tips in contact."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None) -> None:
        """Clear the count of consecutive low-support steps."""
        index_fill_(self.streak, env_ids, 0)

    def __call__(
        self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_stance_tips: int, max_steps: int
    ) -> torch.Tensor:
        """Count consecutive low-support steps and flag environments that reach the limit."""
        stance = fingertip_contact(env, sensor_cfg).sum(dim=-1)
        self.streak = torch.where(stance < min_stance_tips, self.streak + 1, 0)
        return self.streak >= max_steps


def non_finite_state(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Terminate environments whose joint state, root pose or root velocity is not finite."""
    data = env.scene[asset_cfg.name].data
    state = torch.cat(
        (data.joint_pos.torch, data.joint_vel.torch, data.root_pose_w.torch, data.root_vel_w.torch), dim=1
    )
    return ~state.isfinite().all(dim=1)
