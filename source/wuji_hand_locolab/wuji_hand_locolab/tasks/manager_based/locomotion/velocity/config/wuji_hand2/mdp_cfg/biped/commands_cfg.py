# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp


@configclass
class BipedCommandsCfg:
    """Command a constant walking speed along local +Y."""

    twist = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0),
        zero_velocity_threshold=0.03,
        rel_only_lin_vel_x_envs=0.0,
        rel_heading_envs=0.0,
        rel_standing_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.11, 0.11), ang_vel_z=(0.0, 0.0)),
    )
