# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Native Hand2 on a dynamic mount for two-finger walking."""

from pathlib import Path

from isaaclab.assets import ArticulationCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from locolab.assets.robots.common import assetx_export_usd_cfg

from .hand2 import WUJI_HAND2_RIGHT_CFG

FLOATING_XML = Path(__file__).resolve().parent / "xml" / "right_floating.xml"

_spawn = assetx_export_usd_cfg(str(FLOATING_XML), foot_expression="/.*/collisions.*", merge_fixed_joints=False)
WUJI_HAND2_RIGHT_FLOATING_CFG = WUJI_HAND2_RIGHT_CFG.replace(
    spawn=_spawn.replace(
        articulation_props=WUJI_HAND2_RIGHT_CFG.spawn.articulation_props,
        physics_material=WUJI_HAND2_RIGHT_CFG.spawn.physics_material,
        collision_props={
            "/.*/collisions.*": [
                MujocoCollisionCfg(condim=4, priority=1, solref=(0.01, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0))
            ]
        },
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.206), joint_pos={".*": 0.0}),
)
"""Right hand with a dynamic mount. In the neutral pose the digits point along -Z."""
