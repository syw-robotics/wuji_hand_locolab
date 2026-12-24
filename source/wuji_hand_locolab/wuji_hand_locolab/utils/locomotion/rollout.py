# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Sample the first episode of each hand environment and select a trial to replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .metrics import TIP_CONTACT_N, check_motion

# Pack consecutive frames into one device buffer. Optional fields form a suffix:
# ground rolls have neither, velocity tasks add command, and upright gaits add nonfoot.
_FRAME_FIELDS = {
    "position": 3,
    "xyzw": 4,
    "joints": 20,
    "gravity": 3,
    "linear": 3,
    "angular": 3,
    "forces": 5,
    "palm": 1,
    "action": 20,
    "sites": 15,
}
_VELOCITY_FIELDS = {**_FRAME_FIELDS, "command": 3}
_BIPED_FIELDS = {**_VELOCITY_FIELDS, "nonfoot": 1}
_LAYOUTS = {sum(fields.values()): fields for fields in (_FRAME_FIELDS, _VELOCITY_FIELDS, _BIPED_FIELDS)}


def registered_tasks() -> list[str]:
    """Return the training IDs with a registered Hand2 locomotion play environment."""
    import gymnasium as gym

    prefix = "wuji_hand_locolab.tasks.manager_based.locomotion."
    return sorted(
        spec.id
        for spec in gym.registry.values()
        if str((spec.kwargs or {}).get("env_cfg_entry_point", "")).startswith(prefix)
        and spec.id + "-Play" in gym.registry
    )


def command_course(count: int, seed: int) -> np.ndarray:
    """Sample four five-second twists per trial, with a 15% chance of a stop in each interval."""
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import (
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
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import DIGITS, TIP_LINK_NAMES
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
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
        fields = {
            "position": data.root_link_pos_w.torch - raw.scene.env_origins,
            "xyzw": data.root_link_quat_w.torch,
            "joints": data.joint_pos.torch[:, ids],
            "gravity": data.projected_gravity_b.torch,
            "linear": data.root_link_lin_vel_b.torch,
            "angular": data.root_link_ang_vel_b.torch,
            "forces": loads,
            "palm": palm[:, None],
            "action": action,
            "sites": (raw.scene["sites"].data.target_pos_w.torch - raw.scene.env_origins[:, None]).flatten(1),
        }
        if twist is not None:
            fields["command"] = twist
        if pair:
            fields["nonfoot"] = other_load(raw, other)[:, None]
        if step == 0:
            layout = {key: value.shape[1] for key, value in fields.items()}
            width = sum(layout.values())
            if tuple(layout.items()) != tuple(_LAYOUTS.get(width, {}).items()):
                raise ValueError(f"Unexpected hand state layout: {layout}")
            samples = fields["position"].new_empty((steps, env.num_envs, width))
        torch.cat(tuple(fields.values()), dim=1, out=samples[step])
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
    """Split a two-dimensional buffer into named views in the original sampling order."""
    if states.ndim != 2 or states.shape[1] not in _LAYOUTS:
        raise ValueError(f"Unexpected hand state shape {states.shape}. Expected widths {tuple(_LAYOUTS)}.")
    if not np.isfinite(states).all():
        raise ValueError("Non-finite policy rollout")
    layout = _LAYOUTS[states.shape[1]]
    offsets = np.cumsum(list(layout.values()))[:-1]
    trace = dict(zip(layout, np.split(states, offsets, axis=1), strict=True))
    trace["sites"] = trace["sites"].reshape(-1, 5, 3)
    trace["palm"] = trace["palm"][:, 0]
    if "nonfoot" in trace:
        trace["nonfoot"] = trace["nonfoot"][:, 0]
    trace["dt"] = np.array(dt)
    trace["timeout"] = np.array(timeout)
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
