# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Curricula for the velocity command ranges and the joint action scales."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from locolab.utils.curriculum import resume_fields

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@resume_fields(
    "commands.{command_name}.ranges.lin_vel_x",
    "commands.{command_name}.ranges.lin_vel_y",
    "commands.{command_name}.ranges.ang_vel_z",
)
def command_velocity_stages(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, command_name: str, stages: list[dict]
) -> dict[str, float]:
    """Switch the velocity command ranges when training reaches given control steps.

    Each stage holds the ``step`` from which it applies and the ranges ``lin_vel_x``, ``lin_vel_y`` [m/s] and
    ``ang_vel_z`` [rad/s]. Sort the stages by ``step``, because the last one reached wins. All environments share the
    ranges, whatever ``env_ids`` holds, and sample from them at their next command. A ``ResumableCurriculumTermCfg``
    restores them when training resumes.

    Returns:
        The current upper bounds of the three ranges, for logging.
    """
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (
                stage["lin_vel_x"],
                stage["lin_vel_y"],
                stage["ang_vel_z"],
            )
    return {
        "lin_vel_x_max": ranges.lin_vel_x[1],
        "lin_vel_y_max": ranges.lin_vel_y[1],
        "ang_vel_z_max": ranges.ang_vel_z[1],
    }


@resume_fields("curriculum.free_motion.params.steps")
def reduce_free_motion(env: ManagerBasedRLEnv, env_ids: torch.Tensor, steps: int) -> float:
    """Blend the ``joint_pos`` action scales from ``HAND2_POSITION_SCALE`` to the configured ones.

    This eases a pretrained policy into a smaller range of motion. The blend is linear over ``steps`` control steps
    and shared by all environments. On resume, LocoLab restores the duration and control step before the reset that
    recomputes the scales. The configured scales apply from the start if ``steps`` is not positive. Otherwise
    the action must configure ``scale`` as a dictionary with an entry for every joint name.

    Returns:
        The progress from 0 to 1, for logging.
    """
    if steps <= 0:
        return 1.0
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_POSITION_SCALE

    action = env.action_manager.get_term("joint_pos")
    progress = min(env.common_step_counter / steps, 1.0)
    # Interpolate absolute scales, never compound the reduction at successive resets.
    gain = [(1.0 - progress) * HAND2_POSITION_SCALE[j] + progress * action.cfg.scale[j] for j in action.cfg.joint_names]
    action._scale[:] = action._scale.new_tensor(gain)
    return progress
