# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Check the Hand2 source MJCF and the assetx bundles selected by each scene."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaaclab_tasks.utils.hydra import resolve_task_config

import locolab.tasks  # noqa: F401
from locolab.utils.viewer.assets import robot_mjcf_path
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import DIGITS, HAND2_XML_DIR, TIP_LINK_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import FREE_XML, WUJI_HAND2_FREE_CFG
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import FREE_HAND_ACTUATORS, STANCE_JOINT_POS


def test_hand_order_and_limits():
    xml = ElementTree.parse(FREE_XML)
    joints = xml.findall(".//worldbody//joint")
    assert [joint.get("name") for joint in joints if joint.get("type") != "free"] == JOINT_NAMES
    assert len(JOINT_NAMES) == len(STANCE_JOINT_POS) == 20
    # Preserve the position command limits on import. WH120 gains and torques come from Python.
    controls = xml.findall("actuator/*")
    assert [control.get("joint") for control in controls] == JOINT_NAMES
    ranges = {joint.get("name"): joint.get("range") for joint in joints}
    for control in controls:
        assert control.tag == "position"
        assert control.get("ctrlrange") == ranges[control.get("joint")]
        assert set(control.attrib) == {"name", "joint", "ctrlrange"}
    drives = FREE_HAND_ACTUATORS["fingers"]
    for joint in joints:
        if joint.get("type") == "free":
            continue
        assert "actuatorfrcrange" not in joint.attrib
        name = joint.attrib["name"]
        lo, hi = map(float, joint.attrib["range"].split())
        assert lo <= STANCE_JOINT_POS[name] <= hi
        assert drives.joint_effort_limit[name] > 0


@pytest.mark.parametrize(
    "task,source",
    [
        ("Velocity-Flat", "right_free.xml"),
        ("Flip-Forward", "right_free.xml"),
        ("Velocity-Biped-IM", "right_floating.xml"),
        ("Reorient-Cube", "right_reorient.xml"),
    ],
)
def test_scene_uses_matching_assetx_bundle(task, source):
    cfg, _ = resolve_task_config(f"{task}-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    robot = cfg.scene.robot
    usd = Path(robot.spawn.usd_path)
    assert usd.is_file() and robot.mjcf_path is None
    model = robot_mjcf_path(robot)
    assert model == usd.parent.parent / "model.xml"
    xml = ElementTree.parse(model)
    original = ElementTree.parse(HAND2_XML_DIR / source)
    assert xml.getroot().get("model") == original.getroot().get("model")
    mesh_dir = model.parent / xml.find("compiler").get("meshdir", "")
    meshes = xml.findall("./asset/mesh")
    assert len(meshes) == len(original.findall("./asset/mesh")) > 0
    assert all((mesh_dir / mesh.attrib["file"]).is_file() for mesh in meshes)


@pytest.mark.parametrize("task", ["Velocity-Flat", "Velocity-Biped-MR"])
def test_fingertip_sensors_match_the_viewer(task):
    cfg, _ = resolve_task_config(f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    xml = ElementTree.parse(robot_mjcf_path(cfg.scene.robot))
    frames = cfg.scene.sites
    assert frames.prim_path.rsplit("/", 1)[-1] == xml.find("./worldbody/body").attrib["name"]
    for frame, digit, link in zip(frames.target_frames, DIGITS, TIP_LINK_NAMES, strict=True):
        assert frame.name == f"r_{digit}_tip"
        assert frame.prim_path.rsplit("/", 1)[-1] == link
        site = xml.find(f".//body[@name='{link}']/site[@name='{frame.name}']")
        assert frame.offset.pos == tuple(map(float, site.attrib["pos"].split()))


def test_viewer_uses_separate_fixed_and_floating_native_bundles():
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import WUJI_HAND2_RIGHT_CFG
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_floating import WUJI_HAND2_RIGHT_FLOATING_CFG

    fixed = ElementTree.parse(robot_mjcf_path(WUJI_HAND2_RIGHT_CFG))
    floating = ElementTree.parse(robot_mjcf_path(WUJI_HAND2_RIGHT_FLOATING_CFG))
    assert not fixed.findall(".//joint[@type='free']")
    assert len(floating.findall(".//worldbody/body[@name='r_mount']/joint[@type='free']")) == 1
    # A model name and a single free joint are the only intended differences.
    floating.getroot().set("model", fixed.getroot().attrib["model"])
    mount = floating.find(".//worldbody/body[@name='r_mount']")
    mount.remove(mount.find("joint[@type='free']"))
    assert ElementTree.canonicalize(ElementTree.tostring(fixed.getroot()), strip_text=True) == ElementTree.canonicalize(
        ElementTree.tostring(floating.getroot()), strip_text=True
    )


def test_wh120_mount_relative_to_the_native_hand():
    """Keep the WH120 observation axes and check geometry against the unmodified SDK hand."""
    native = mujoco.MjModel.from_xml_path(str(HAND2_XML_DIR / "right.xml"))
    free = mujoco.MjModel.from_xml_path(str(robot_mjcf_path(WUJI_HAND2_FREE_CFG)))
    wrist = native.body("r_wrist")
    free_wrist = free.body("r_wrist")
    # MJCF quaternions are scalar-first. Both rotations map out of the shared wrist frame.
    native_to_free = (
        Rotation.from_quat(free_wrist.quat, scalar_first=True) * Rotation.from_quat(wrist.quat, scalar_first=True).inv()
    )
    expected = Rotation.from_quat([0.667749, -0.340657, -0.350640, 0.561351], scalar_first=True)
    assert (expected.inv() * native_to_free).magnitude() < 5e-6
    np.testing.assert_allclose(native_to_free.apply(wrist.pos), free_wrist.pos, atol=1e-7)

    # WH120 merges each sensor pad into the distal link. Subtree masses still agree.
    for index in range(1, free.nbody):
        body = free.body(index)
        np.testing.assert_allclose(body.subtreemass, native.body(body.name).subtreemass, atol=1e-8)
    for name in JOINT_NAMES:
        np.testing.assert_allclose(free.joint(name).axis, native.joint(name).axis, atol=1e-7)
        np.testing.assert_allclose(free.joint(name).range, native.joint(name).range, atol=1e-7)
    for digit in DIGITS:
        tip = f"r_{digit}_tip"
        np.testing.assert_allclose(free.site(tip).pos, native.site(tip).pos, atol=1e-7)
