# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Stance-relative hand targets and optional motor torque-speed limiting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

from locolab.tasks.manager_based.locomotion.velocity.mdp.actions.delayed_actions import EncoderBiasJointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions_cfg import StanceJointPositionActionCfg


class StanceJointPositionAction(EncoderBiasJointPositionAction):
    """Turn normalized actions into smoothed joint position targets around the stance.

    Each control step clips the action to [-1, 1], scales it and adds the offset. The
    result is constrained by both the soft limits and any narrower per-joint ``clip`` bounds [rad] before smoothing.
    ``raw_actions`` holds the clipped action.

    Targets refer to encoder readings. The parent class removes the encoder bias when it writes them to the drives.
    """

    cfg: StanceJointPositionActionCfg

    def __init__(self, cfg: StanceJointPositionActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if not 0.0 < cfg.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        self._limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        if cfg.clip is not None:
            # Restrict drive targets without changing the encoder normalization seen by a trained actor.
            lower = self._limits[..., 0].maximum(self._clip[..., 0])
            upper = self._limits[..., 1].minimum(self._clip[..., 1])
            if not (lower <= upper).all():
                raise ValueError("Action clip bounds must intersect the soft joint limits.")
            self._limits = torch.stack((lower, upper), dim=-1)
        self._no_load_speed = None
        if cfg.no_load_speed is not None:
            # The hand is the first articulation. Only its own base precedes the driven joints.
            # A separate free object adds six world DOFs that do not belong to the hand.
            manager = env.sim.backend_manager
            solver = manager.backend.solver
            dofs = solver.mjc_jnt_to_newton_dof.numpy()[0].tolist()
            ids = self._asset.map_joint_ids_to_backend(self._joint_ids.tolist())
            root_dofs = self._asset.num_base_dofs
            self._jnt_ids = torch.tensor([dofs.index(root_dofs + i) for i in ids], device=self.device)
            self._force_range = wp.to_torch(solver.mjw_model.jnt_actfrcrange)
            self._no_load_speed = torch.tensor(
                [cfg.no_load_speed[name] for name in self._joint_names], device=self.device
            )

    def process_actions(self, actions: torch.Tensor) -> None:
        """Apply the same position control law at every step, including stops and landings."""
        self._raw_actions.copy_(actions.clamp(-1.0, 1.0))
        self._update_targets(self._raw_actions * self._scale, self.cfg.alpha)

    def _update_targets(self, residual: torch.Tensor, alpha: float | torch.Tensor) -> None:
        targets = (self._offset + residual).clamp(self._limits[..., 0], self._limits[..., 1])
        self._processed_actions.lerp_(targets, alpha)

    def apply_actions(self) -> None:
        """Write the targets to the joint drives, refreshing the torque limits first if ``no_load_speed`` is set.

        The limit on torque along the joint velocity falls linearly to zero at the no-load speed. Torque against the
        velocity keeps the full effort limit.
        """
        if self._no_load_speed is not None:
            # Recompute every physics step. Motoring tapers off, braking stays at full torque.
            data = self._asset.data
            speed = data.joint_vel.torch[:, self._joint_ids] / self._no_load_speed
            limit = data.joint_effort_limits.torch[:, self._joint_ids]
            self._force_range[:, self._jnt_ids, 0] = -limit * (1.0 + speed).clamp(0.0, 1.0)
            self._force_range[:, self._jnt_ids, 1] = limit * (1.0 - speed).clamp(0.0, 1.0)
        super().apply_actions()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Restart the filter from the encoder reading of the reset pose, so that the targets start without a jump."""
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        measured = self._asset.data.joint_pos.torch + self._encoder_bias
        self._processed_actions[ids] = measured[ids][:, self._joint_ids]
