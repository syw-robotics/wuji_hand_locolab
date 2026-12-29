# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Configuration for the stance-relative joint position action."""

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity.mdp.actions import JointPositionActionCfg

from .stance_actions import StanceJointPositionAction


@configclass
class StanceJointPositionActionCfg(JointPositionActionCfg):
    """Smooth targets around the asset stance. Alpha is the new target fraction per step.

    Optional no-load speeds in rad/s set the motor torque envelope.
    """

    class_type: type = StanceJointPositionAction
    alpha: float = 0.5
    no_load_speed: dict[str, float] | None = None
