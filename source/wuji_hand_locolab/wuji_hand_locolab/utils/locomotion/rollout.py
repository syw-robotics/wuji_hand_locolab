# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Sample the first episode of each hand environment and select a trial to replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import TIP_CONTACT_N
from .metrics import check_motion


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


def load_command_course(path: Path, count: int, dt: float) -> np.ndarray:
    """Expand a 20-second CSV of body-frame velocity commands to one twist per control step and trial."""
    with path.open(encoding="utf-8") as file:
        if file.readline().strip() != "duration_s,vx_m_s,vy_m_s,yaw_rad_s":
            raise ValueError("Expected CSV header duration_s,vx_m_s,vy_m_s,yaw_rad_s")
        rows = np.loadtxt(file, delimiter=",", ndmin=2)
    if rows.shape[1] != 4 or not np.isfinite(rows).all():
        raise ValueError("Each course segment needs a duration and three finite velocities.")
    durations = rows[:, 0]
    steps = np.rint(durations / dt)
    if np.any(steps < 1) or not np.allclose(steps * dt, durations, rtol=0, atol=1e-8):
        raise ValueError(f"Segment durations must be positive multiples of {dt} s.")
    if not np.isclose(steps.sum() * dt, 20.0, rtol=0, atol=1e-8):
        raise ValueError("A command course must last 20 seconds.")
    twists = np.repeat(rows[:, 1:].astype(np.float32), steps.astype(int), axis=0)
    return np.repeat(twists[:, None, :], count, axis=1)


@torch.inference_mode()
def simulate(env, policy, steps: int, course: np.ndarray | None = None) -> list[dict[str, np.ndarray]]:
    """Run deterministic policy inference until each environment resets or the step budget runs out.

    The course has shape (commands, environments, 3) in m/s, m/s and rad/s. Each command lasts five seconds
    unless one command is supplied per control step. Sample the state before each action, so the returned
    traces omit the reset pose of the next episode.
    """
    from isaaclab.envs.mdp import root_pos_w
    from isaaclab.managers import SceneEntityCfg

    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import TIP_SENSOR_NAMES, TIP_SITE_NAMES
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import (
        COMMAND,
        FINGERS,
        TIP_CONTACT,
    )
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp import (
        center_of_mass,
        ground_loads,
        palm_on_ground,
    )

    obs, _ = env.reset()
    raw = env.unwrapped
    recorder = raw.recorder_manager
    limits = recorder.get_term("joint_limits") if "joint_limits" in recorder.active_terms else None
    # FrameTransformer can otherwise expose the preceding episode at reset.
    raw.scene["sites"].update(0.0, force_recompute=True)
    robot = raw.scene["robot"]
    data = robot.data
    pair = getattr(raw.cfg, "pair", None)
    jump = hasattr(raw.cfg.rewards, "launch")
    cube = raw.scene.rigid_objects.get("object")
    if robot.is_fixed_base:
        raise RuntimeError("Expected the floating hand.")
    site_names = raw.scene["sites"].data.target_frame_names
    if list(site_names) != TIP_SITE_NAMES:
        raise RuntimeError(f"Unexpected site order {site_names}")

    # Resolve fresh selectors once per scene. Full ordered selections can stay as slices.
    joints = FINGERS.copy()
    if pair:
        from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.biped import other_load

        tips = SceneEntityCfg("ground_contact", body_names=TIP_SENSOR_NAMES, preserve_order=True)
        palm_links = SceneEntityCfg("ground_contact", body_names=["r_mount", "r_wrist"])
        other = raw.termination_manager.get_term_cfg("nonfoot").params["sensor_cfg"]
        selectors = (joints, tips, palm_links)
    else:
        tips = TIP_CONTACT.copy()
        selectors = (joints, tips)
    for selector in selectors:
        selector.resolve(raw.scene)
        selector.finalize(env.device)
    contact = raw.scene[tips.name]
    commands = raw.command_manager
    twist = commands.get_command(COMMAND) if COMMAND in commands.active_terms else None
    if course is not None:
        if twist is None or pair or course.shape not in ((4, env.num_envs, 3), (steps, env.num_envs, 3)):
            raise ValueError("The command course requires a flat hand velocity policy.")
        # Use the manager's layout so a change in term order cannot overwrite joint or IMU channels.
        command_ids = raw.observation_manager.group_obs_term_layout["policy"]["command"]
        if command_ids.shape != (1, 3):
            raise ValueError("A command course requires one three-axis velocity observation without history.")
        command_ids = command_ids[0].to(env.device)
        torch.testing.assert_close(obs["policy"].index_select(1, command_ids), twist)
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
            obs["policy"].index_copy_(1, command_ids, twist)
        action = policy(obs)
        matrix = contact.data.force_matrix_w.torch
        loads = ground_loads(matrix[:, tips.body_ids]).reshape(env.num_envs, 5, -1).sum(dim=-1)
        if pair:
            palm = matrix[:, palm_links.body_ids].norm(dim=-1).sum(dim=(1, 2)) > TIP_CONTACT_N
        else:
            palm = palm_on_ground(raw)
        fields = {
            "position": root_pos_w(raw),
            "xyzw": data.root_link_quat_w.torch,
            "joints": data.joint_pos.torch[:, joints.joint_ids],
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
        if jump:
            # The history covers all physics steps since the preceding action, on all hand links.
            history = raw.scene["ground_contact"].data.force_matrix_w_history.torch
            fields["ground_load"] = ground_loads(history).sum(dim=-1).amax(dim=1, keepdim=True)
            fields["com"] = center_of_mass(raw) - raw.scene.env_origins
        if cube is not None:
            fields["cube_position"] = cube.data.root_pos_w.torch - raw.scene.env_origins
            fields["cube_xyzw"] = cube.data.root_quat_w.torch
        if step == 0:
            layout = {key: value.shape[1] for key, value in fields.items()}
            width = sum(layout.values())
            if limits is not None:
                layout["joint_margin"] = layout["joints"]
                layout["peak_speed_ratio"] = layout["joints"]
                layout["above_no_load_fraction"] = layout["joints"]
            # Copy the live simulation views into one device buffer. Transfer only after the rollout.
            samples = fields["position"].new_empty((steps, env.num_envs, sum(layout.values())))
        torch.cat(tuple(fields.values()), dim=1, out=samples[step, :, :width])
        obs, _, done, _ = env.step(action)
        if limits is not None:
            diagnostics = (limits.margin, limits.peak_speed_ratio, limits.above_no_load / raw.cfg.decimation)
            torch.cat(diagnostics, dim=1, out=samples[step, :, width:])
        policy.reset(done)
        ends[step, :, 0].copy_(done)
        # The Z-RL wrapper omits time_outs for finite horizons.
        ends[step, :, 1].copy_(raw.reset_time_outs)
        if env.num_envs == 1 and done[0].item():
            break
    traces = first_episodes(samples[: step + 1].cpu().numpy(), ends[: step + 1].cpu().numpy(), layout, raw.step_dt)
    for trace in traces:
        if pair:
            trace["pair"] = np.array(pair)
        if jump:
            target = raw.cfg.rewards.launch.params
            trace["launch"] = np.array([target["forward"], target["yaw"]])
        if hasattr(raw.cfg.rewards, "tracking"):
            trace["motion"] = np.array(raw.cfg.rewards.tracking.params["motion"])
        if hasattr(raw.cfg.rewards, "flip_rate"):
            trace["roll_axis"] = np.array(raw.cfg.rewards.flip_rate.params["axis"])
    return traces


def first_episodes(
    states: np.ndarray, ends: np.ndarray, layout: dict[str, int], dt: float
) -> list[dict[str, np.ndarray]]:
    """Split the sampled columns once, then keep each world's first episode through its last pre-reset frame.

    The first two axes are time and environment. The last axis of ``ends`` holds done and timeout flags.
    """
    columns = np.split(states, np.cumsum(list(layout.values()))[:-1], axis=2)
    fields = dict(zip(layout, columns, strict=True))
    fields["sites"] = fields["sites"].reshape(*states.shape[:2], 5, 3)
    fields["palm"] = fields["palm"].squeeze(-1)
    if "nonfoot" in fields:
        fields["nonfoot"] = fields["nonfoot"].squeeze(-1)
    traces = []
    for i in range(states.shape[1]):
        resets = np.flatnonzero(ends[:, i, 0])
        n = int(resets[0]) + 1 if len(resets) else len(states)
        # A solver fault can leave non-finite diagnostics on the final physics step.
        # Preserve the valid prefix and count the world as failed even at the timeout boundary.
        invalid = np.flatnonzero(~np.isfinite(states[:n, i]).all(axis=1))
        if invalid.size:
            n = int(invalid[0])
        trace = {name: values[: max(1, n), i] for name, values in fields.items()}
        if n == 0:
            # The first pre-action state can be valid even if the very first physics step failed.
            for field in ("joint_margin", "peak_speed_ratio", "above_no_load_fraction"):
                trace.pop(field, None)
            if not all(np.isfinite(values).all() for values in trace.values()):
                raise ValueError(f"Non-finite initial policy state in environment {i}")
        trace["dt"] = np.array(dt)
        trace["non_finite"] = np.array(bool(invalid.size))
        trace["timeout"] = np.array(not invalid.size and ends[n - 1, i, 1])
        trace["terminated"] = np.array(bool(len(resets) or invalid.size) and not bool(trace["timeout"]))
        traces.append(trace)
    return traces


def save_trial_metrics(dst: Path, trials: list[dict]) -> tuple[int, dict]:
    """Save batch results and select the first passing trial, falling back to trial zero."""
    if len(trials) == 1:
        key, passed = check_motion(trials[0])
        return 0, {**trials[0], key: passed}
    for i, result in enumerate(trials):
        result["trial"] = i
        key, passed = check_motion(result)
        result[key] = passed
    (dst / "trials.json").write_text(json.dumps(trials, indent=2, allow_nan=False) + "\n")
    successes = [i for i, record in enumerate(trials) if record[key]]
    selected = successes[0] if successes else 0
    return selected, dict(trials[selected], trials=len(trials), successes=len(successes))
