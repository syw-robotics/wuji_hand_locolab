# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Free right Wuji Hand 2 that stands on its five fingertips."""

from pathlib import Path

from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonArticulationCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

from locolab.assets.robots.common import assetx_export_usd_cfg

from .hand2 import WUJI_HAND2_RIGHT_CFG
from .hand2_free_actuators import FREE_HAND_ACTUATORS, STANCE_JOINT_POS

FREE_XML = Path(__file__).resolve().parent / "xml" / "right_free.xml"

STANCE_HEIGHT = 0.132


# assetx flattens the link hierarchy. Keep r_mount dynamic and r_wrist separate
# so that palm contacts can be filtered against just the ground.
_spawn = assetx_export_usd_cfg(str(FREE_XML), foot_expression="/.*/collisions.*", merge_fixed_joints=False)
WUJI_HAND2_FREE_CFG = WUJI_HAND2_RIGHT_CFG.replace(
    spawn=_spawn.replace(
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
        collision_props={
            "/.*/collisions.*": [
                MujocoCollisionCfg(
                    condim=4, priority=1, solref=(-1000.0, -100.0), solimp=(0.95, 0.995, 0.001, 0.5, 2.0)
                )
            ]
        },
        physics_material=[
            UsdPhysicsRigidBodyMaterialCfg(static_friction=0.7, dynamic_friction=0.7, restitution=0.0),
            NewtonMaterialCfg(torsional_friction=0.0075, rolling_friction=0.0001),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, STANCE_HEIGHT), joint_pos=STANCE_JOINT_POS),
    actuators=FREE_HAND_ACTUATORS,
    soft_joint_pos_limit_factor=0.9,
)
