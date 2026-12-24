# Copyright (c) 2026, Wuji Technology Co., Ltd.
# Adapted from wuji-mjlab (https://github.com/wuji-technology/wuji-mjlab).
# Original code is licensed under Apache-2.0; see licenses/wuji-mjlab/.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Shared assetx configuration and fingertip frames for right-hand variants."""

from pathlib import Path
from xml.etree import ElementTree

from filelock import FileLock

from isaaclab.actuators import ActuatorBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg

from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonArticulationCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

from locolab.assets.robots.common import LocoLabArticulationCfg, assetx_export_usd_cfg
from locolab.utils.viewer.assets import robot_mjcf_path

from .hand2_actuators import HAND2_DRIVE

HAND2_XML_DIR = Path(__file__).resolve().parent / "xml"

# Thumb to pinky, four joints each, in wuji_sdk order.
HAND2_JOINT_SDK_NAMES = list(HAND2_DRIVE)
HAND2_POSITION_SCALE = {name: 0.25 * limit / kp for name, (kp, _, limit) in HAND2_DRIVE.items()}

DIGITS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
TIP_SITE_NAMES = [f"r_{digit}_tip" for digit in DIGITS]
TIP_LINK_NAMES = [f"r_{digit}_distal" for digit in DIGITS]
# The native hand has a separate sensor pad. WH120 merges the pad into its distal link.
TIP_SENSOR_NAMES = [f"r_{digit}_{part}" for digit in DIGITS for part in ("distal", "tip_sensor_frame")]


def hand2_right_cfg(
    xml_path: Path,
    *,
    init_state: ArticulationCfg.InitialStateCfg,
    actuators: dict[str, ActuatorBaseCfg],
    collision: MujocoCollisionCfg,
    torsional_friction: float = 0.005,
    fixed_mount: bool = False,
) -> LocoLabArticulationCfg:
    """Export the selected Hand2 MJCF and apply its Newton contact and mount settings."""
    colliders = "/.*/collisions.*"
    # Concurrent first imports can otherwise replace each other's meshes before assetx writes its stamp.
    with FileLock(xml_path.parent / ".locolab_usd_cache" / f"{xml_path.stem}.lock"):
        spawn = assetx_export_usd_cfg(asset_path=str(xml_path), foot_expression=colliders, merge_fixed_joints=False)
    if fixed_mount:
        # A kinematic mount becomes a mocap body in Newton, so reorientation resets can tilt the hand.
        spawn.rigid_props = {
            "/.*": [spawn.rigid_props],
            "/r_mount": [UsdPhysicsRigidBodyCfg(kinematic_enabled=True)],
        }
    return LocoLabArticulationCfg(
        deployment_robot="wuji_hand_2",
        spawn=spawn.replace(
            articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
            collision_props={colliders: [collision]},
            physics_material=[
                UsdPhysicsRigidBodyMaterialCfg(static_friction=0.7, dynamic_friction=0.7, restitution=0.0),
                NewtonMaterialCfg(torsional_friction=torsional_friction, rolling_friction=0.0001),
            ],
        ),
        init_state=init_state,
        actuators=actuators,
        joint_sdk_names=HAND2_JOINT_SDK_NAMES,
    )


def fingertip_frames_cfg(robot: LocoLabArticulationCfg) -> FrameTransformerCfg:
    """Read the five tip offsets from the assetx bundle in SDK order and track them relative to the mount.

    The hand must be spawned at ``{ENV_REGEX_NS}/Robot``.
    """
    xml_path = robot_mjcf_path(robot)
    xml = ElementTree.parse(xml_path)
    frames = []
    for name, link in zip(TIP_SITE_NAMES, TIP_LINK_NAMES, strict=True):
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
