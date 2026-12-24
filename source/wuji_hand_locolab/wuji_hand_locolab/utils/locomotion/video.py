# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Render recorded Hand2 poses with contact, heading and footwork overlays."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import FINGER_PAIRS
from .metrics import TIP_CONTACT_N, heading_change, initial_heading, roll_angle, step_events

TASK_TITLES = {
    "Velocity-FiveFinger-WujiHand2": "Five-finger walk",
    "Velocity-Biped-MR-High-Curl-WujiHand2": "Middle + ring / high / curl",
    "Velocity-Biped-IM-High-Curl-WujiHand2": "Index + middle / high / curl",
    "Velocity-Biped-MR-Curl-WujiHand2": "Middle + ring / curl",
    "Velocity-Biped-IM-Curl-WujiHand2": "Index + middle / curl",
    "Velocity-Flat-WujiHand2": "Fingertip walk",
    "Velocity-Omni-WujiHand2": "Omnidirectional walk",
    "Velocity-OmniSmooth-WujiHand2": "Smooth omnidirectional",
    "Velocity-Forward-WujiHand2": "Forward",
    "Velocity-Biped-IM-WujiHand2": "Index + middle",
    "Velocity-Biped-MR-WujiHand2": "Middle + ring",
    "Velocity-Biped-IM-High-WujiHand2": "Index + middle / high step",
    "Velocity-Biped-MR-High-WujiHand2": "Middle + ring / high step",
    "Velocity-Smooth-WujiHand2": "Smooth forward",
    "Velocity-Backward-WujiHand2": "Reverse",
    "Velocity-Strafe-WujiHand2": "Sidestep",
    "Velocity-Pivot-WujiHand2": "Pivot",
    "Velocity-Arc-WujiHand2": "Curve",
    "Recovery-Side-WujiHand2": "Self-righting",
    "Flip-Forward-WujiHand2": "Forward roll",
    "Flip-Side-WujiHand2": "Side roll",
}


def draw_contacts(image: np.ndarray, forces: np.ndarray, palm: bool) -> None:
    """Draw the contact state of each digit and the palm onto a 1280 x 720 RGB frame in place.

    The letters T, I, M, R and L stand for thumb, index, middle, ring and pinky. A digit lights up above
    ``TIP_CONTACT_N``, the ground load that also counts as contact in ``metrics``.
    """
    dark = (21, 29, 41)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(image, (788, 648), (1258, 695), dark, -1)
    cv2.putText(image, "CONTACT", (804, 679), font, 0.62, (232, 241, 244), 2, cv2.LINE_AA)
    for i, (digit, force) in enumerate(zip("TIMRL", forces, strict=True)):
        x = 923 + 45 * i
        active = force > TIP_CONTACT_N
        color = (108, 222, 207) if active else (58, 72, 89)
        cv2.rectangle(image, (x, 655), (x + 35, 688), color, -1)
        width = cv2.getTextSize(digit, font, 0.6, 2)[0][0]
        ink = dark if active else (179, 192, 204)
        cv2.putText(image, digit, (x + (35 - width) // 2, 678), font, 0.6, ink, 2, cv2.LINE_AA)
    cv2.rectangle(image, (1154, 655), (1245, 688), (250, 192, 106) if palm else (58, 72, 89), -1)
    cv2.putText(image, "PALM", (1173, 678), font, 0.6, dark if palm else (179, 192, 204), 2, cv2.LINE_AA)


def plan_view(trace: dict) -> tuple[np.ndarray, float]:
    """Scale the recorded path to the inset, with the initial heading pointing right."""
    heading = initial_heading(trace)
    c, s = np.cos(heading), np.sin(heading)
    xy = trace["position"][:, :2]
    local = (xy - xy[0]) @ np.array([[c, s], [s, -c]])
    pixels_per_m = 152.0 / max(0.25, float(np.ptp(local, axis=0).max()))
    center = (local.max(axis=0) + local.min(axis=0)) / 2
    return np.rint((local - center) * pixels_per_m + [1146, 208]).astype(np.int32), pixels_per_m


def draw_path(image: np.ndarray, path: np.ndarray, scale: float, i: int, yaw: float, command: np.ndarray) -> None:
    """Overlay the top view, instantaneous heading and velocity command on an RGB frame."""
    dark, teal, white = (21, 29, 41), (105, 219, 205), (230, 240, 245)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(image, (1034, 83), (1258, 347), dark, -1)
    cv2.putText(image, "TOP VIEW", (1051, 110), font, 0.54, white, 1, cv2.LINE_AA)
    cv2.line(image, (1052, 324), (1052 + round(0.1 * scale), 324), white, 3, cv2.LINE_AA)
    cv2.putText(image, "10 cm", (1063 + round(0.1 * scale), 330), font, 0.48, white, 1, cv2.LINE_AA)
    cv2.circle(image, tuple(path[0]), 5, white, 2, cv2.LINE_AA)
    cv2.polylines(image, [path[: i + 1]], False, teal, 3, cv2.LINE_AA)
    end = path[i] + np.rint(21 * np.array([np.cos(yaw), -np.sin(yaw)])).astype(np.int32)
    cv2.arrowedLine(image, tuple(path[i]), tuple(end), (255, 189, 83), 3, cv2.LINE_AA, tipLength=0.48)
    vx, vy, wz = command
    text = f"CMD  {vx:+.2f}  {vy:+.2f} m/s   {wz:+.2f} rad/s"
    cv2.rectangle(image, (246, 648), (762, 695), dark, -1)
    cv2.putText(image, text, (260, 679), font, 0.63, teal, 2, cv2.LINE_AA)


def render_footwork(renderer, data, camera, options, image: np.ndarray, center: np.ndarray, steps: int) -> None:
    """Show both walking fingers in a second view of the same simulation state."""
    camera.lookat[:] = (center[0], center[1], 0.027)
    renderer.update_scene(data, camera=camera, scene_option=options)
    close_up = renderer.render()[238:481, 424:856]
    cv2.rectangle(image, (818, 341), (1258, 628), (21, 29, 41), -1)
    image[381:624, 822:1254] = close_up
    cv2.putText(image, "FRONT VIEW", (835, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (232, 241, 244), 1, cv2.LINE_AA)
    cv2.putText(
        image, f"{steps:02d} STEPS", (1132, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (105, 219, 205), 1, cv2.LINE_AA
    )


def render(
    trace: dict, task: str, output: Path, encoder: str, iteration: int, model_path: Path, trial_label: str = ""
) -> None:
    """Render the recorded poses at the control rate and verify fingertip positions against the trace."""
    import mujoco

    from locolab.utils.viewer.assets import load_mjcf_model
    from locolab.utils.viewer.utils import xyzw_to_wxyz
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import TIP_SITE_NAMES

    width, height = 1280, 720
    biped = task.startswith("Velocity-Biped")

    def configure(spec: mujoco.MjSpec) -> None:
        """Add the offscreen camera settings, floor and lighting to the viewer model."""
        spec.visual.global_.offwidth = width
        spec.visual.global_.offheight = height
        spec.visual.global_.fovy = 36
        spec.visual.quality.shadowsize = 2048
        spec.visual.quality.offsamples = 4
        spec.add_texture(
            name="grid",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=(0.48, 0.58, 0.66) if biped else (0.2, 0.26, 0.33),
            rgb2=(0.62, 0.71, 0.77) if biped else (0.26, 0.32, 0.39),
            width=512,
            height=512,
        )
        floor = spec.add_material(name="floor", texuniform=True, texrepeat=(5, 5))
        floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1), material="floor")
        spec.worldbody.add_light(
            pos=(0.5, -0.5, 1.4),
            dir=(-0.3, 0.3, -1),
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=(0.68, 0.68, 0.68),
        )

    model = load_mjcf_model(model_path, configure=configure)
    # The free hand travels several times its own length beyond the initial shadow frustum.
    xy = trace["position"][:, :2]
    midpoint = (xy.max(axis=0) + xy.min(axis=0)) / 2
    model.stat.center[:2] = midpoint
    model.stat.extent = max(1.2, float(np.linalg.norm(np.ptp(xy, axis=0))) + 0.6)
    data = mujoco.MjData(model)
    joints = [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES]
    quaternions = xyzw_to_wxyz(trace["xyzw"])
    sites = [model.site(name).id for name in TIP_SITE_NAMES]
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    walk = task.startswith("Velocity")
    roll = task.startswith("Flip")
    yaw = np.rad2deg(heading_change(trace)) if walk else None
    heading = initial_heading(trace)
    camera.azimuth = (148 if "Strafe" in task else 72) + np.rad2deg(heading)
    if walk:
        path, path_scale = plan_view(trace)
    camera.elevation = -23 if walk else -16
    camera.distance = 0.52
    if biped:
        feet = FINGER_PAIRS[task.split("-")[2]]
        landings = sorted(k for foot in feet for k, _ in step_events(trace, foot))
        camera.azimuth = 152 + np.rad2deg(heading)
        camera.elevation = -17
        camera.distance = 0.55
        az = np.deg2rad(camera.azimuth)
        offset = 0.086 * np.array([np.sin(az), -np.cos(az)])
        front = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(front)
        front.azimuth = 246 + np.rad2deg(heading)
        front.elevation = -10
        front.distance = 0.315
    if not walk:
        # A fixed broadside view keeps takeoff and landing equally close to the lens.
        dx, dy = xy[-1] - xy[0]
        direction = np.arctan2(dy, dx) if np.hypot(dx, dy) > 0.05 else heading - (np.pi / 2 if "Side" in task else 0)
        camera.azimuth = 90 + np.rad2deg(direction)
        camera.distance = max(0.56, float(np.linalg.norm(np.ptp(xy, axis=0)) + 0.23))
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    fps = round(1 / float(trace["dt"]))
    if task.startswith("Flip-Forward"):
        camera.distance = max(camera.distance, 0.65)
    title = TASK_TITLES.get(task, task.removesuffix("-WujiHand2"))
    title += trial_label
    command = [
        encoder,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    frames = len(trace["position"])
    if roll:
        axis = 0 if "Side" in task else 1
        angle = roll_angle(trace["gravity"], axis)
        degrees = np.rad2deg(angle - angle[0])
    with (
        mujoco.Renderer(model, height=height, width=width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as proc,
    ):
        for i in range(frames):
            data.qpos[:3] = trace["position"][i]
            data.qpos[3:7] = quaternions[i]
            data.qpos[joints] = trace["joints"][i]
            mujoco.mj_forward(model, data)
            if i:
                np.testing.assert_allclose(data.site_xpos[sites], trace["sites"][i], atol=5e-4, rtol=0.0)
            center = trace["position"][max(0, i - 12) : i + 13, :2].mean(axis=0)
            if not walk:
                center = midpoint
            camera.lookat[:] = (center[0] + (0.065 if walk else 0.015), center[1], 0.08)
            if biped:
                camera.lookat[:2] = center + offset
                camera.lookat[2] = 0.105
            renderer.update_scene(data, camera=camera, scene_option=options)
            image = renderer.render()
            if biped:
                # Smooth only the camera target. Both cameras render the identical unmodified qpos.
                window = trace["sites"][max(1, i - 6) : i + 7, feet, :2]
                focus = window.mean(axis=(0, 1)) if len(window) else data.site_xpos[sites, :2][list(feet)].mean(axis=0)
                render_footwork(
                    renderer, data, front, options, image, focus, np.searchsorted(landings, i, side="right")
                )
            cv2.rectangle(image, (0, 0), (width, 63), (21, 29, 41), -1)
            cv2.putText(
                image,
                "Wuji Hand 2   /   " + title,
                (26, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (242, 248, 250),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                f"SIM   |   Z-RL PPO {iteration:05d}   |   {i / fps:.2f} s",
                (810, 41),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (138, 218, 220),
                2,
                cv2.LINE_AA,
            )
            if task.startswith(("Velocity-Pivot", "Velocity-Arc")):
                label = f"Yaw {yaw[i]:+.0f} deg"
            elif biped or task.startswith("Velocity-Strafe"):
                dx, dy = xy[i] - xy[0]
                label = f"Y  {-dx * np.sin(heading) + dy * np.cos(heading):+.2f} m"
            elif task.startswith("Recovery"):
                tilt = np.arccos(np.clip(-trace["gravity"][i, 2], -1, 1))
                label = f"Tilt {np.rad2deg(tilt):.0f} deg"
            elif walk:
                dx, dy = xy[i] - xy[0]
                label = f"X  {dx * np.cos(heading) + dy * np.sin(heading):+.2f} m"
            else:
                label = f"Roll  {degrees[i]:+.0f} deg"
            cv2.rectangle(image, (22, 648), (229, 695), (21, 29, 41), -1)
            cv2.putText(image, label, (38, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (232, 241, 244), 2, cv2.LINE_AA)
            if walk and "command" in trace:
                draw_path(image, path, path_scale, i, np.deg2rad(yaw[i] + (90 if biped else 0)), trace["command"][i])
            draw_contacts(image, trace["forces"][i], bool(trace["palm"][i]))
            cv2.rectangle(image, (0, height - 5), (round(width * (i + 1) / frames), height), (95, 211, 207), -1)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
