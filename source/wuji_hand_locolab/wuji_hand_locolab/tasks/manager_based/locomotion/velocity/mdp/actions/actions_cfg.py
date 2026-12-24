# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Configuration for the stance-relative joint position action."""

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity.mdp.actions import JointPositionActionCfg

from .stance_actions import StanceJointPositionAction


@configclass
class StanceJointPositionActionCfg(JointPositionActionCfg):
    """Scale and smooth position targets relative to a fixed stance.

    The filter weight ``alpha`` specifies the fraction of the new target at each control step.
    ``digit_scale`` multiplies the joint scales in SDK order. When set, ``no_load_speed`` gives
    each motor's speed at zero torque in rad/s.

    A nonnegative ``settle_start_s`` fades the action toward ``settle_residual`` over
    ``settle_duration_s``. At zero command, a positive ``stand_alpha`` blends in the standing
    pose using the 20 joint offsets in ``stand_offset`` [rad].
    """

    class_type: type = StanceJointPositionAction
    alpha: float = 0.5
    no_load_speed: dict[str, float] | None = None
    digit_scale: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    settle_start_s: float = -1.0
    settle_duration_s: float = 0.65
    settle_residual: float = 0.0
    # Zero disables the separate standing target and the twist-command lookup.
    stand_alpha: float = 0.0
    stand_offset: tuple[float, ...] = (0.0,) * 20
