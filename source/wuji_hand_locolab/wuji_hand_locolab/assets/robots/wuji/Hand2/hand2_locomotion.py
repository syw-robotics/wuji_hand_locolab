# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Native Hand2 on a dynamic mount for two-finger walking, and the fingertip frames of all locomotion tasks."""

from pathlib import Path
from xml.etree import ElementTree

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from locolab.assets.robots.common import assetx_export_usd_cfg

from .hand2 import WUJI_HAND2_RIGHT_CFG
from .hand2_actuators import HAND2_DRIVE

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
    soft_joint_pos_limit_factor=0.9,
)
"""Right hand with a dynamic mount. In the neutral pose the digits point along -Z."""

HAND2_POSITION_SCALE = {name: 0.25 * limit / kp for name, (kp, _, limit) in HAND2_DRIVE.items()}

DIGITS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
TIP_LINK_NAMES = [f"r_{digit}_distal" for digit in DIGITS]


def fingertip_frames_cfg(xml_path: str | Path = FLOATING_XML) -> FrameTransformerCfg:
    """Read the five tip offsets from MJCF in SDK order and track them relative to the mount.

    The hand must be spawned at ``{ENV_REGEX_NS}/Robot``.
    """
    xml = ElementTree.parse(xml_path)
    frames = []
    for digit, link in zip(DIGITS, TIP_LINK_NAMES, strict=True):
        name = f"r_{digit}_tip"
        site = xml.find(f".//body[@name='{link}']/site[@name='{name}']")
        if site is None:
            raise ValueError(f"Missing fingertip {name} on {link} in {xml_path}")
        frames.append(
            FrameTransformerCfg.FrameCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{link}",
                name=name,
                offset=OffsetCfg(pos=tuple(map(float, site.attrib["pos"].split()))),
            )
        )
    return FrameTransformerCfg(prim_path="{ENV_REGEX_NS}/Robot/r_mount", target_frames=frames)
