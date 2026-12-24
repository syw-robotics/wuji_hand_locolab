# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Record and score Wuji Hand 2 policies in the registered LocoLab play environment.

Each checkpoint gets one selected trace, its metrics and an optional video rendered from the recorded poses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils.hydra import resolve_task_config, setup_preset_cli

import locolab.tasks  # noqa: F401
from locolab.utils.mdp2.backend import make_mdp_env
from wuji_hand_locolab.utils.locomotion_metrics import (
    TIP_CONTACT_N,
    check_motion,
    evaluate_trace,
    heading_change,
    initial_heading,
    measure_walking_contact,  # noqa: F401 - imported by the batch evaluation tool
    roll_angle,
    step_events,
    walked,  # noqa: F401 - imported by the batch evaluation tool
)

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


def configure(args: argparse.Namespace, cfg) -> None:
    """Apply trial settings in place and fix the reset pose for a single trial."""
    cfg.scene.num_envs = args.trials
    cfg.seed = args.seed
    if args.trials == 1:
        pose = {}
        if args.task.startswith("Recovery"):
            low, high = cfg.events.reset_base.params["pose_range"]["roll"]
            mid = (low + high) / 2
            pose = {"roll": (mid, mid)}
        cfg.events.reset_base.params.update(pose_range=pose, velocity_range={})
        cfg.events.reset_robot_joints.params.update(position_range=(0.0, 0.0), velocity_range=(0.0, 0.0))
    if args.task.startswith("Velocity"):
        command = cfg.commands.twist
        command.debug_vis = False
        if not args.task.startswith(("Velocity-Flat", "Velocity-Omni")):
            return
        command.rel_standing_envs = 0.0
        command.ranges.lin_vel_x = (args.speed, args.speed)
        command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)


def command_course(count: int, seed: int) -> np.ndarray:
    """Sample four five-second twists per trial, with a 15% chance of a stop in each interval."""
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.commands_cfg import (
        TWIST_STAGES,
    )

    low, high = np.array(TWIST_STAGES[-1]).T
    rng = np.random.default_rng(seed)
    targets = rng.uniform(low, high, (4, count, 3)).astype(np.float32)
    targets[rng.random((4, count)) < 0.15] = 0.0
    return targets


@torch.inference_mode()
def simulate(
    env, runner, checkpoint: Path, steps: int, course: np.ndarray | None = None
) -> list[dict[str, np.ndarray]]:
    """Run deterministic policy inference until each environment resets or the step budget runs out.

    The course has shape (commands, environments, 3) in m/s, m/s and rad/s. Each command lasts five seconds
    unless one command is supplied per control step. Sample the state before each action, so the returned
    traces omit the reset pose of the next episode.
    """
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import DIGITS, TIP_LINK_NAMES
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp import ground_loads, palm_on_ground

    runner.load(str(checkpoint), map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)
    obs, _ = env.reset()
    raw = env.unwrapped
    # FrameTransformer can otherwise expose the preceding episode at reset.
    raw.scene["sites"].update(0.0, force_recompute=True)
    robot = raw.scene["robot"]
    data = robot.data
    pair = getattr(raw.cfg, "pair", None)
    tips = raw.scene["ground_contact" if pair else "fingertip_contact"]
    ids, names = robot.find_joints(JOINT_NAMES, preserve_order=True)
    if pair:
        from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.biped import other_load

        names_by_digit = [f"r_{d}_{part}" for d in DIGITS for part in ("distal", "tip_sensor_frame")]
        tip_ids, _ = tips.find_sensors(names_by_digit, preserve_order=True)
        palm_ids, _ = tips.find_sensors(["r_mount", "r_wrist"])
        other = raw.termination_manager.get_term_cfg("nonfoot").params["sensor_cfg"]
    else:
        tip_ids, _ = tips.find_sensors(TIP_LINK_NAMES, preserve_order=True)
    if names != JOINT_NAMES or robot.is_fixed_base:
        raise RuntimeError("Expected the floating hand in SDK joint order.")
    site_names = raw.scene["sites"].data.target_frame_names
    if list(site_names) != [f"r_{digit}_tip" for digit in DIGITS]:
        raise RuntimeError(f"Unexpected site order {site_names}")
    # Resolve the index tensors once, outside the control loop.
    ids = torch.as_tensor(ids, device=env.device)
    tip_ids = torch.as_tensor(tip_ids, device=env.device)
    if pair:
        palm_ids = torch.as_tensor(palm_ids, device=env.device)
    command_manager = getattr(raw, "command_manager", None)
    twist = (
        command_manager.get_command("twist") if command_manager and "twist" in command_manager.active_terms else None
    )
    if course is not None:
        # The last three actor channels are the joystick command. Never write poses or velocities.
        if (
            twist is None
            or obs["policy"].shape[1] != 69
            or course.shape not in ((4, env.num_envs, 3), (steps, env.num_envs, 3))
        ):
            raise ValueError("The command course requires a flat hand velocity policy.")
        torch.testing.assert_close(obs["policy"][:, -3:], twist)
        targets = torch.as_tensor(course, device=env.device)
        block_steps = 1 if len(course) == steps else round(5.0 / raw.step_dt)
        if len(course) * block_steps < steps:
            raise ValueError("Command schedule ends before the requested horizon.")

    if steps <= 0:
        raise ValueError("The rollout must have a positive horizon.")
    ends = torch.empty((steps, env.num_envs, 2), device=env.device, dtype=torch.bool)
    for step in range(steps):
        if course is not None:
            twist.copy_(targets[step // block_steps])
            obs["policy"][:, -3:].copy_(twist)
        action = policy(obs)
        matrix = tips.data.force_matrix_w.torch
        loads = ground_loads(matrix[:, tip_ids]).reshape(env.num_envs, 5, -1).sum(dim=-1)
        if pair:
            palm = matrix[:, palm_ids].norm(dim=-1).sum(dim=(1, 2)) > TIP_CONTACT_N
        else:
            palm = palm_on_ground(raw)
        fields = (
            data.root_link_pos_w.torch - raw.scene.env_origins,
            data.root_link_quat_w.torch,
            data.joint_pos.torch[:, ids],
            data.projected_gravity_b.torch,
            data.root_link_lin_vel_b.torch,
            data.root_link_ang_vel_b.torch,
            loads,
            palm[:, None],
            action,
            (raw.scene["sites"].data.target_pos_w.torch - raw.scene.env_origins[:, None]).flatten(1),
            *((twist,) if twist is not None else ()),
            *((other_load(raw, other)[:, None],) if pair else ()),
        )
        if step == 0:
            width = sum(field.shape[1] for field in fields)
            samples = fields[0].new_empty((steps, env.num_envs, width))
        torch.cat(fields, dim=1, out=samples[step])
        obs, _, done, info = env.step(action)
        policy.reset(done)
        ends[step, :, 0].copy_(done)
        ends[step, :, 1].copy_(info["time_outs"])
        if env.num_envs == 1 and done[0].item():
            break
    states = samples[: step + 1].cpu().numpy()
    terminal = ends[: step + 1].cpu().numpy()
    traces = []
    for i in range(env.num_envs):
        resets = np.flatnonzero(terminal[:, i, 0])
        n = int(resets[0]) + 1 if len(resets) else len(states)
        trace = unpack(states[:n, i], raw.step_dt, bool(terminal[n - 1, i, 1]))
        trace["terminated"] = np.array(bool(len(resets)) and not bool(trace["timeout"]))
        traces.append(trace)
    return traces


def unpack(states: np.ndarray, dt: float, timeout: bool) -> dict[str, np.ndarray]:
    """Split packed state samples into named arrays for the offline metrics and renderer."""
    if not np.isfinite(states).all():
        raise ValueError("Non-finite policy rollout")
    trace = dict(
        position=states[:, :3],
        xyzw=states[:, 3:7],
        joints=states[:, 7:27],
        gravity=states[:, 27:30],
        linear=states[:, 30:33],
        angular=states[:, 33:36],
        forces=states[:, 36:41],
        palm=states[:, 41],
        action=states[:, 42:62],
        sites=states[:, 62:77].reshape(-1, 5, 3),
        dt=np.array(dt),
        timeout=np.array(timeout),
    )
    if states.shape[1] == 81:
        trace["nonfoot"] = states[:, 80]
    if states.shape[1] >= 80:
        trace["command"] = states[:, 77:80]
    return trace


def save_trial_metrics(dst: Path, trials: list[dict]) -> tuple[int, dict]:
    """Save batch results and select the first passing trial, falling back to trial zero."""
    if len(trials) == 1:
        key, passed = check_motion(trials[0])
        return 0, {**trials[0], key: passed}
    for i, result in enumerate(trials):
        result["trial"] = i
        key, passed = check_motion(result)
        result[key] = passed
    (dst / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    successes = [i for i, record in enumerate(trials) if record[key]]
    selected = successes[0] if successes else 0
    return selected, dict(trials[selected], trials=len(trials), successes=len(successes))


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

    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_locomotion import DIGITS

    width, height = 1280, 720
    biped = task.startswith("Velocity-Biped")
    xml = ElementTree.parse(model_path).getroot()
    compiler = xml.find("compiler")
    compiler.set("meshdir", str((model_path.parent / compiler.get("meshdir", "")).resolve()))
    visual = ElementTree.SubElement(xml, "visual")
    ElementTree.SubElement(visual, "global", offwidth=str(width), offheight=str(height), fovy="36")
    ElementTree.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    asset = xml.find("asset")
    ElementTree.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=".48 .58 .66" if biped else ".2 .26 .33",
        rgb2=".62 .71 .77" if biped else ".26 .32 .39",
        width="512",
        height="512",
    )
    ElementTree.SubElement(asset, "material", name="floor", texture="grid", texuniform="true", texrepeat="5 5")
    world = xml.find("worldbody")
    ElementTree.SubElement(world, "geom", type="plane", size="0 0 .1", material="floor")
    ElementTree.SubElement(world, "light", pos=".5 -.5 1.4", dir="-.3 .3 -1", type="directional", diffuse=".68 .68 .68")
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    # The free hand travels several times its own length beyond the initial shadow frustum.
    xy = trace["position"][:, :2]
    midpoint = (xy.max(axis=0) + xy.min(axis=0)) / 2
    model.stat.center[:2] = midpoint
    model.stat.extent = max(1.2, float(np.linalg.norm(np.ptp(xy, axis=0))) + 0.6)
    data = mujoco.MjData(model)
    joints = [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES]
    sites = [model.site(f"r_{digit}_tip").id for digit in DIGITS]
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
        from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.biped import PAIRS

        feet = PAIRS[task.split("-")[2]]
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
    title = TASK_TITLES[task]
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
            data.qpos[3:7] = trace["xyzw"][i, [3, 0, 1, 2]]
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


def main() -> None:
    """Score all checkpoints in one simulation, then render the selected trials after closing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tuple(TASK_TITLES))
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, help="Forward speed for Flat, Omni or OmniSmooth in m/s (default 0.12).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trials", type=int, default=1, help="Use multiple randomized Play resets and report each trial."
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--course", action="store_true", help="Run Flat, Omni or OmniSmooth with four five-second velocity commands."
    )
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    if args.trials <= 0:
        parser.error("Use a positive number of trials.")
    if args.course and (args.speed is not None or not args.task.startswith(("Velocity-Flat", "Velocity-Omni"))):
        parser.error("--course requires Flat, Omni or OmniSmooth without --speed.")
    if args.speed is not None and not args.task.startswith(("Velocity-Flat", "Velocity-Omni")):
        parser.error("Only Flat, Omni and OmniSmooth accept --speed.")
    if args.speed is None:
        args.speed = 0.12
    if args.task.startswith("Velocity") and args.trials > 1 and args.speed == 0:
        parser.error("Randomized walking trials require a nonzero speed.")
    if len({p.stem for p in args.checkpoint}) != len(args.checkpoint):
        parser.error("Each checkpoint needs a distinct filename within an output directory.")
    task = args.task + "-Play"
    cfg, agent_cfg = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=overrides)
    configure(args, cfg)
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    results = []
    with launch_simulation(cfg, args):
        from z_rl.runners import OnPolicyRunner

        from locolab.utils.mdp2.backend import wrap_z_rl_env

        env = wrap_z_rl_env(make_mdp_env(task, cfg, "torch"), clip_actions=agent_cfg.clip_actions)
        try:
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
            course = command_course(env.num_envs, args.seed) if args.course else None
            steps = min(env.max_episode_length, round((20 if args.course else 8) / env.unwrapped.step_dt))
            for ckpt in args.checkpoint:
                dst = output / ckpt.stem
                dst.mkdir(parents=True, exist_ok=True)
                env.unwrapped.seed(args.seed)
                traces = simulate(env, runner, ckpt.resolve(strict=True), steps, course)
                trials = [evaluate_trace(args.task, t, args.speed, args.course) for t in traces]
                i, result = save_trial_metrics(dst, trials)
                trace = traces[i]
                label = f"   /   trial {i + 1} of {len(trials)}" if len(trials) > 1 else ""
                result.update(
                    checkpoint=str(ckpt),
                    checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                    task=args.task,
                    seed=args.seed,
                    iteration=runner.current_learning_iteration,
                )
                print("ROLLOUT", json.dumps(result), flush=True)
                np.savez_compressed(dst / "trace.npz", **trace)
                (dst / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                results.append((dst, trace, runner.current_learning_iteration, label))
        finally:
            env.close()
    if not args.no_video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from locolab.utils.viewer.assets import robot_mjcf_path

        model_path = robot_mjcf_path(cfg.scene.robot)
        for dst, trace, iteration, label in results:
            render(trace, args.task, dst / "rollout.mp4", args.ffmpeg, iteration, model_path, label)


if __name__ == "__main__":
    main()
