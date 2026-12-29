# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Playback of policies trained with per-digit gains or scripted stance transitions."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import current_time_s
from isaaclab.utils import configclass

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES
from wuji_hand_locolab.utils.locomotion import STANDING_EPS

from .actions_cfg import StanceJointPositionActionCfg
from .stance_actions import StanceJointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from locolab.tasks.manager_based.locomotion.velocity.mdp.actions import JointPositionActionCfg


class LegacyStanceAction(StanceJointPositionAction):
    """Restore the action map recorded alongside earlier demo weights."""

    cfg: LegacyStanceActionCfg

    def __init__(self, cfg: LegacyStanceActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if cfg.settle_duration_s <= 0.0 or not 0.0 <= cfg.settle_residual <= 1.0:
            raise ValueError("Invalid landing duration or residual.")
        if len(cfg.digit_scale) != 5 or min(cfg.digit_scale) < 0:
            raise ValueError("Expected five nonnegative digit scales.")
        if any(scale != 1.0 for scale in cfg.digit_scale):
            if list(self._joint_names) != HAND2_JOINT_SDK_NAMES:
                raise ValueError("Digit scales require the Hand2 SDK joint order.")
            self._scale = self._scale * torch.tensor(cfg.digit_scale, device=self.device).repeat_interleave(4)
        if not 0.0 <= cfg.stand_alpha <= 1.0:
            raise ValueError("stand_alpha must be in [0, 1].")
        if cfg.stand_alpha:
            if len(cfg.stand_offset) != 20 or list(self._joint_names) != HAND2_JOINT_SDK_NAMES:
                raise ValueError("A standing target requires all 20 Hand2 joints in SDK order.")
            # This offset is in radians and independent of the moving policy's residual scales.
            self._stand_offset = torch.tensor(cfg.stand_offset, dtype=torch.float32, device=self.device)

    def _update_targets(self, residual: torch.Tensor, alpha: float | torch.Tensor) -> None:
        if self.cfg.settle_start_s >= 0.0:
            # Fade the roll target back toward stance through the same torque-limited PD drives.
            t = current_time_s(self._env)
            u = ((t - self.cfg.settle_start_s) / self.cfg.settle_duration_s).clamp(0.0, 1.0)
            residual *= 1.0 - (1.0 - self.cfg.settle_residual) * u.square() * (3.0 - 2.0 * u)
        if self.cfg.stand_alpha:
            command = self._env.command_manager.get_command("twist")
            still = (command.abs() <= STANDING_EPS).all(dim=1, keepdim=True)
            residual = torch.where(still, self._stand_offset, residual)
            alpha = torch.where(still, self.cfg.stand_alpha, self.cfg.alpha)
        super()._update_targets(residual, alpha)


@configclass
class LegacyStanceActionCfg(StanceJointPositionActionCfg):
    """Read the extra fields only when playing an older Z-RL checkpoint."""

    class_type: type = LegacyStanceAction
    digit_scale: tuple[float, ...] = (1.0,) * 5
    settle_start_s: float = -1.0
    settle_duration_s: float = 0.65
    settle_residual: float = 0.0
    stand_alpha: float = 0.0
    stand_offset: tuple[float, ...] = (0.0,) * 20


def playback_action_cfg(action: JointPositionActionCfg, configs: list[dict]) -> JointPositionActionCfg:
    """Select the saved action mapping without modifying the environment during validation."""
    if not isinstance(action, StanceJointPositionActionCfg):
        return action
    legacy = {"digit_scale" in ((cfg.get("actions") or {}).get("joint_pos") or {}) for cfg in configs}
    if len(legacy) > 1:
        raise ValueError("Checkpoints use different action maps. Record them separately.")
    cls = LegacyStanceActionCfg if True in legacy else StanceJointPositionActionCfg
    if type(action) is cls:
        return action
    # Copy only shared fields so the new class supplies its own action implementation.
    return cls(
        **{
            field.name: getattr(action, field.name)
            for field in fields(StanceJointPositionActionCfg)
            if field.init and field.name != "class_type"
        }
    )
