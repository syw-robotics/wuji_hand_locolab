# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Render recorded Hand2 poses with contact, heading and footwork overlays."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import FINGER_PAIRS
from .metrics import TIP_CONTACT_N, TIP_SUPPORT_N, heading_change, initial_heading, roll_angle, step_events


def draw_contacts(image: np.ndarray, forces: np.ndarray, palm: bool, threshold: float) -> None:
    """Draw the contact state of each digit and the palm onto a 1280 x 720 RGB frame in place.

    The letters T, I, M, R and L stand for thumb, index, middle, ring and pinky. A digit lights up above
    the ground load threshold used by the corresponding measurement.
    """
    dark = (21, 29, 41)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(image, (788, 648), (1258, 695), dark, -1)
    cv2.putText(image, "CONTACT", (804, 679), font, 0.62, (232, 241, 244), 2, cv2.LINE_AA)
    for i, (digit, force) in enumerate(zip("TIMRL", forces, strict=True)):
        x = 923 + 45 * i
        active = force > threshold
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


def motion_label(trace: dict, i: int, yaw: np.ndarray | None, degrees: np.ndarray | None) -> str:
    """Show a measurement for the current command or the timed motion."""
    if "launch" in trace:
        return f"CoM {trace['com'][i, 2] * 100:.1f} cm"
    if "cube_position" in trace:
        return f"Cube {trace['cube_position'][i, 0] - trace['cube_position'][0, 0]:+.2f} m"
    if degrees is not None:
        return f"Roll  {degrees[i]:+.0f} deg"
    if yaw is None:
        tilt = np.arccos(np.clip(-trace["gravity"][i, 2], -1, 1))
        return f"Tilt {np.rad2deg(tilt):.0f} deg"
    vx, vy, wz = trace["command"][i]
    if wz:
        return f"Yaw {yaw[i]:+.0f} deg"
    heading = initial_heading(trace)
    dx, dy = trace["position"][i, :2] - trace["position"][0, :2]
    if abs(vy) > abs(vx):
        return f"Y  {-dx * np.sin(heading) + dy * np.cos(heading):+.2f} m"
    return f"X  {dx * np.cos(heading) + dy * np.sin(heading):+.2f} m"


def render(
    trace: dict,
    output: Path,
    encoder: str,
    iteration: int,
    model_path: Path,
    trial_label: str = "",
    *,
    cube_path: Path | None = None,
    clean: bool = False,
) -> None:
    """Render the recorded poses at the control rate and verify fingertip positions against the trace."""
    import mujoco

    from locolab.utils.viewer.assets import load_mjcf_model
    from locolab.utils.viewer.utils import xyzw_to_wxyz
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import TIP_SITE_NAMES

    width, height = 1280, 720
    biped = "pair" in trace

    def configure(spec: mujoco.MjSpec) -> None:
        """Add the offscreen camera settings, floor and lighting to the viewer model."""
        if cube_path is not None:
            cube = mujoco.MjSpec.from_file(str(cube_path))
            spec.attach(cube, frame=spec.worldbody.add_frame(), prefix="push_")
        spec.visual.global_.offwidth = width
        spec.visual.global_.offheight = height
        spec.visual.global_.fovy = 36
        spec.visual.quality.shadowsize = 2048
        spec.visual.quality.offsamples = 4
        spec.add_texture(
            name="grid",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=(0.2, 0.26, 0.33),
            rgb2=(0.26, 0.32, 0.39),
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
    model.vis.headlight.ambient[:] = 0.42
    model.stat.center[:2] = midpoint
    model.stat.extent = max(1.2, float(np.linalg.norm(np.ptp(xy, axis=0))) + 0.6)
    data = mujoco.MjData(model)
    joints = [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES]
    quaternions = xyzw_to_wxyz(trace["xyzw"])
    sites = [model.site(name).id for name in TIP_SITE_NAMES]
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    walk = "command" in trace
    roll = "roll_axis" in trace
    jump = "launch" in trace
    if roll:
        axis = int(trace["roll_axis"])
        title = "Side roll" if axis == 0 else "Forward roll"
    elif "motion" in trace:
        title = {"wave": "Index wave", "dip": "Fingertip dips", "sway": "Side sway"}[str(trace["motion"])]
    elif jump:
        title = "Fingertip jump"
    elif cube_path is not None:
        title = "Cube push"
    elif biped:
        title = {"IM": "Index + middle", "MR": "Middle + ring"}[str(trace["pair"])]
    elif walk:
        title = "Omnidirectional walk"
    else:
        title = "Self-righting"
    threshold = 0.1 if biped else TIP_SUPPORT_N if walk else TIP_CONTACT_N
    yaw = np.rad2deg(heading_change(trace)) if walk else None
    if walk or jump:
        # Include fingertips when framing takeoff, landing and standing poses.
        bounds = np.vstack((xy, trace["sites"][:, :, :2].reshape(-1, 2)))
        midpoint = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
        span = np.linalg.norm(np.ptp(bounds, axis=0))
    heading = initial_heading(trace)
    if walk:
        path, path_scale = plan_view(trace)
        camera.azimuth = 222 + np.rad2deg(heading)
        camera.elevation = -37
        camera.distance = 0.63
        # A stationary camera keeps short walks and stops legible against the floor.
        follow = span > 0.43
    else:
        camera.elevation = -25
    if biped:
        feet = FINGER_PAIRS[str(trace["pair"])]
        landings = sorted(k for foot in feet for k, _ in step_events(trace, foot))
        camera.azimuth = 138 + np.rad2deg(heading)
        camera.elevation = -20
        camera.distance = 0.55
        az = np.deg2rad(camera.azimuth)
        offset = (0 if clean else 0.086) * np.array([np.sin(az), -np.cos(az)])
        front = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(front)
        front.azimuth = 246 + np.rad2deg(heading)
        front.elevation = -10
        front.distance = 0.315
    if not walk:
        # A fixed broadside view keeps takeoff and landing equally close to the lens.
        dx, dy = xy[-1] - xy[0]
        direction = (
            np.arctan2(dy, dx) if np.hypot(dx, dy) > 0.05 else heading - (0 if roll and axis == 1 else np.pi / 2)
        )
        camera.azimuth = 90 + np.rad2deg(direction)
        camera.distance = max(0.56, float(np.linalg.norm(np.ptp(xy, axis=0)) + 0.23))
    if "motion" in trace:
        camera.distance = 0.45
        camera.azimuth = (174 if str(trace["motion"]) == "sway" else 72) + np.rad2deg(heading)
    if jump:
        # Keep a stationary ground reference throughout takeoff and landing.
        camera.azimuth = 108 + np.rad2deg(heading)
        camera.elevation = -36 if trace["launch"][1] else -20
        camera.distance = max(0.56, 1.55 * span)
    if cube_path is not None:
        camera.azimuth = 120 + np.rad2deg(heading)
        camera.distance = 0.60
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    fps = round(1 / float(trace["dt"]))
    if roll and axis == 1:
        camera.distance = max(camera.distance, 0.65)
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
    degrees = None
    if roll:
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
            if cube_path is not None:
                data.qpos[-7:-4] = trace["cube_position"][i]
                data.qpos[-4:] = xyzw_to_wxyz(trace["cube_xyzw"][i])
            mujoco.mj_forward(model, data)
            if i:
                np.testing.assert_allclose(data.site_xpos[sites], trace["sites"][i], atol=5e-4, rtol=0.0)
            center = trace["position"][max(0, i - 12) : i + 13, :2].mean(axis=0)
            camera.lookat[:] = (*midpoint, 0.052)
            if walk and follow:
                camera.lookat[:2] = center
            if jump:
                camera.lookat[:] = (center[0], center[1], 0.10)
            if cube_path is not None:
                camera.lookat[:2] = (center + trace["cube_position"][i, :2]) / 2
            if biped:
                camera.lookat[:2] = center + offset
                camera.lookat[2] = 0.105
            renderer.update_scene(data, camera=camera, scene_option=options)
            image = renderer.render()
            if clean:
                proc.stdin.write(image.tobytes())
                continue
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
                f"SIM   |   Model {iteration}   |   {i / fps:.2f} s",
                (810, 41),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (138, 218, 220),
                2,
                cv2.LINE_AA,
            )
            label = motion_label(trace, i, yaw, degrees)
            cv2.rectangle(image, (22, 648), (229, 695), (21, 29, 41), -1)
            cv2.putText(image, label, (38, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (232, 241, 244), 2, cv2.LINE_AA)
            if walk:
                draw_path(image, path, path_scale, i, np.deg2rad(yaw[i] + (90 if biped else 0)), trace["command"][i])
            draw_contacts(image, trace["forces"][i], bool(trace["palm"][i]), threshold)
            cv2.rectangle(image, (0, height - 5), (round(width * (i + 1) / frames), height), (95, 211, 207), -1)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
