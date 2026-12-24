# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp

TWIST_STAGES = (
    ((-0.12, 0.18), (-0.08, 0.08), (-0.25, 0.25)),
    ((-0.14, 0.20), (-0.10, 0.10), (-0.32, 0.32)),
    ((-0.18, 0.24), (-0.14, 0.14), (-0.45, 0.45)),
)


@configclass
class CommandsCfg:
    """Velocity commands in the root frame, drawn from the first stage of ``TWIST_STAGES`` until a task widens it."""

    twist = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0),
        rel_standing_envs=0.15,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=TWIST_STAGES[0][0], lin_vel_y=TWIST_STAGES[0][1], ang_vel_z=TWIST_STAGES[0][2]
        ),
    )


def maneuver_commands(vx: float, vy: float, yaw: float) -> CommandsCfg:
    """Hold a body-frame twist (vx and vy in m/s, yaw rate in rad/s) for an entire episode."""
    commands = CommandsCfg()
    twist = commands.twist
    twist.rel_standing_envs = 0.0
    twist.ranges.lin_vel_x = (vx, vx)
    twist.ranges.lin_vel_y = (vy, vy)
    twist.ranges.ang_vel_z = (yaw, yaw)
    return commands


@configclass
class BipedCommandsCfg:
    """Command a constant walking speed along local +Y."""

    twist = loco_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0),
        zero_velocity_threshold=0.03,
        rel_only_lin_vel_x_envs=0.0,
        rel_heading_envs=0.0,
        rel_standing_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=loco_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.11, 0.11), ang_vel_z=(0.0, 0.0)
        ),
    )
