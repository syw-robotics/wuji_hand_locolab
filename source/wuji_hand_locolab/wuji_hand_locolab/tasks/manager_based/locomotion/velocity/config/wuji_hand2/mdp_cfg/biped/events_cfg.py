# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp

from .....mdp import biped
from .. import FINGERS


@configclass
class BipedEventsCfg:
    """Resets with a random heading and small offsets, without domain randomization or pushes."""

    check_mount = EventTermCfg(func=biped.check_mount, mode="startup")
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"yaw": (-math.pi, math.pi), "x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": FINGERS, "position_range": (-0.005, 0.005), "velocity_range": (-0.02, 0.02)},
    )
