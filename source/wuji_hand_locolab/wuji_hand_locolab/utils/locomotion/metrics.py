# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Score a single hand episode without loading a simulator.

Traces use one row per control step. ``dt`` is the step duration [s]. ``timeout`` and ``terminated``
describe the end of the episode. Positions and fingertip sites are in metres relative to the
environment origin, with world axes. Root orientation uses scalar-last quaternions (``xyzw``).
Gravity, linear velocity [m/s], angular velocity [rad/s] and commanded twist use root axes.

``joints`` stores 20 joint angles [rad] in SDK order. ``forces`` holds the five fingertip ground
loads [N] from thumb to little finger. ``palm`` indicates mount or wrist contact. For two-finger
gaits, ``nonfoot`` is the peak total ground load [N] on other links over a control step.
For rolls, ``joint_margin`` holds each joint's minimum signed distance [rad] to either physical
limit during that control step. Negative values indicate an excursion beyond the model range.
``peak_speed_ratio`` is the peak absolute speed divided by the motor's no-load speed, per joint and interval.
``above_no_load_fraction`` counts the fraction of physics steps above that speed within each interval.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from . import FINGER_PAIRS

TIP_CONTACT_N = 0.05


def _heading(xyzw: np.ndarray) -> np.ndarray:
    """Return the yaw [rad] of the root X axis projected onto the ground plane."""
    x, y, z, w = xyzw.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def initial_heading(trace: dict) -> float:
    """Return the yaw [rad] of the first frame, the reference direction for forward and lateral travel."""
    return float(_heading(trace["xyzw"][0]))


def heading_change(trace: dict) -> np.ndarray:
    """Return the yaw [rad] relative to the first frame, unwrapped so that full turns accumulate."""
    heading = np.unwrap(_heading(trace["xyzw"]))
    return heading - heading[0]


def roll_angle(gravity: np.ndarray, axis: int) -> np.ndarray:
    """Unwrap rotation from upright [rad] around the local X or Y axis using projected gravity."""
    return np.unwrap(np.arctan2((2 * axis - 1) * gravity[:, 1 - axis], -gravity[:, 2]))


def metrics(task: str, trace: dict, speed: float) -> dict:
    """Measure the motion of one episode in the initial heading frame.

    Tracking errors compare root-frame velocities to the command at each step. Scalar command fields describe
    the first step. For rolls, compare the turn inferred from gravity with accumulated body-axis rotation.
    """
    t = trace
    g = t["gravity"]
    n = len(g)
    grounded = t["forces"] > TIP_CONTACT_N
    contacts = grounded.sum(axis=1)
    final = slice(-min(n, 25), None)
    result = dict(
        frames=n,
        seconds=n * float(t["dt"]),
        timeout=bool(t["timeout"]),
        displacement_m=(t["position"][-1] - t["position"][0]).tolist(),
        final_height_m=float(t["position"][-1, 2]),
        min_height_m=float(t["position"][:, 2].min()),
        final_upright=float(-g[final, 2].mean()),
        final_stance_tips=float(contacts[final].mean()),
        final_palm_contact=float(t["palm"][final].mean()),
        peak_inversion=float(g[:, 2].max()),
        final_spin_rad_s=float(np.linalg.norm(t["angular"][final], axis=-1).mean()),
    )
    if task.startswith("Velocity"):
        heading = initial_heading(t)
        dx, dy = result["displacement_m"][:2]
        commands = t.get("command")
        if commands is None:
            commands = np.broadcast_to([speed, 0, 0], (n, 3))
        vx, vy, yaw = (float(v) for v in commands[0])
        stance = grounded[1:] & grounded[:-1]
        direction = commands[:, :2] / np.maximum(np.linalg.norm(commands[:, :2], axis=1, keepdims=True), 1.0e-8)
        projected = ((t["linear"][:, :2] - commands[:, :2]) * direction).sum(axis=1)
        slip = np.linalg.norm(np.diff(t["sites"][:, :, :2], axis=0), axis=-1) / float(t["dt"])
        result.update(
            forward_m=float(dx * np.cos(heading) + dy * np.sin(heading)),
            lateral_m=float(-dx * np.sin(heading) + dy * np.cos(heading)),
            mean_stance_site_speed_m_s=float(slip[stance].mean()) if stance.any() else None,
            mean_stance_tips=float(contacts.mean()),
            palm_contact_fraction=float(t["palm"].mean()),
            command_m_s=vx,
            lateral_command_m_s=vy,
            yaw_command_rad_s=yaw,
            mean_lateral_m_s=float(t["linear"][:, 1].mean()),
            yaw_rad=float(heading_change(t)[-1]),
            mean_yaw_rad_s=float(t["angular"][:, 2].mean()),
            planar_mae_m_s=float(np.linalg.norm(t["linear"][:, :2] - commands[:, :2], axis=1).mean()),
            yaw_mae_rad_s=float(np.abs(t["angular"][:, 2] - commands[:, 2]).mean()),
            max_radius_m=float(np.linalg.norm(t["position"][:, :2] - t["position"][0, :2], axis=1).max()),
            mean_forward_m_s=float(t["linear"][:, 0].mean()),
            command_axis_mae_m_s=float(np.abs(projected).mean()),
            # The longitudinal error excludes commanded lateral motion.
            tracking_mae_m_s=float(np.abs(t["linear"][:, 0] - commands[:, 0]).mean()),
            tip_touchdowns=(grounded[1:] & ~grounded[:-1]).sum(axis=0).tolist(),
        )
    elif task.startswith("Recovery"):
        result.update(
            starting_tilt_deg=float(np.rad2deg(np.arccos(np.clip(-g[0, 2], -1, 1)))),
            final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(-g[-1, 2], -1, 1)))),
            palm_contact_frames=int(np.count_nonzero(t["palm"])),
        )
    else:
        axis = 0 if "Side" in task else 1
        angle = roll_angle(g, axis)
        # Consecutive body-frame rotations are invariant to the quaternion sign.
        orientation = Rotation.from_quat(t["xyzw"])
        da = (orientation[:-1].inv() * orientation[1:]).as_rotvec()[:, axis] if n > 1 else np.empty(0)
        time = np.arange(n) * float(t["dt"])
        result.update(
            turns=float((angle[-1] - angle[0]) / (2 * np.pi)),
            body_axis_turns=float(da.sum() / (2 * np.pi)),
            axis_deviation=float(np.abs(g[:, axis]).max()),
            palm_contact_frames=int(np.count_nonzero(t["palm"])),
            roll_palm_frames=int(np.count_nonzero(t["palm"][(time >= 0.5) & (time <= 1.5)])),
            landing_upright_min=float(-g[time >= 1.8, 2].max()) if time[-1] >= 1.8 else None,
        )
        if "joint_margin" in t:
            margin = t["joint_margin"]
            step, joint = np.unravel_index(margin.argmin(), margin.shape)
            excursions = np.flatnonzero((margin < 0).any(axis=1))
            result.update(
                min_joint_margin_deg=float(np.rad2deg(margin[step, joint])),
                min_margin_joint_index=int(joint),
                min_margin_step=int(step),
                first_joint_limit_step=int(excursions[0]) if excursions.size else None,
                joint_limit_steps=int(excursions.size),
            )
        if "action" in t:
            magnitude = np.abs(t["action"])
            result["action_clip_fraction"] = float((magnitude > 1.0).mean())
            result["action_near_limit_fraction"] = float((magnitude >= 0.95).mean())
        if "peak_speed_ratio" in t:
            result["peak_speed_ratio"] = float(t["peak_speed_ratio"].max())
        if "above_no_load_fraction" in t:
            result["above_no_load_fraction"] = float(t["above_no_load_fraction"].mean())
    return result


def measure_smoothness(trace: dict) -> dict:
    """Estimate joint velocity, acceleration and jerk RMS by finite differences after the first 0.5 s."""
    dt = float(trace["dt"])
    q = trace["joints"][round(0.5 / dt) :].astype(np.float64)
    if len(q) < 4:
        return {}
    result = {}
    delta = q
    for order, key in enumerate(("velocity", "acceleration", "jerk"), 1):
        delta = np.diff(delta, axis=0)
        diff = delta / dt**order
        result[f"joint_{key}_rms"] = float(np.sqrt(np.mean(diff**2)))
    return result


def step_events(trace: dict, foot: int) -> list[tuple[int, float]]:
    """Return landing frames and tip lifts [m] after at least two unloaded samples and 2 mm of lift."""
    loaded = trace["forces"][:, foot] > 0.1
    z = trace["sites"][:, foot, 2]
    off = np.flatnonzero(~loaded[1:] & loaded[:-1]) + 1
    on = np.flatnonzero(loaded[1:] & ~loaded[:-1]) + 1
    events = []
    for start, index in zip(off, np.searchsorted(on, off, side="right"), strict=True):
        if index == len(on):
            break
        end = int(on[index])
        lift = float(z[start:end].max() - max(z[start - 1], z[end]))
        if end - start >= 2 and lift >= 0.002:
            events.append((end, lift))
    return events


def measure_footwork(trace: dict) -> dict:
    """Measure wrist stability and contact transitions after the initial 0.5 s."""
    dt = float(trace["dt"])
    start = round(0.5 / dt)
    z = trace["position"][start:, 2]
    if len(z) < 2:
        return {}
    support = trace["forces"][start:] > 0.1
    # Count only complete interruptions, not the initial touchdown after a reset.
    off = support[:-1] & ~support[1:]
    on = ~support[:-1] & support[1:]
    brief = 0
    for frames in range(1, round(0.06 / dt)):
        gap = off[:-frames] & on[frames:]
        for offset in range(1, frames):
            gap &= ~support[1 + offset : len(support) - frames + offset]
        brief += int(gap.sum())
    seconds = (len(z) - 1) * dt
    angular = trace["angular"][start:, :2]
    return dict(
        wrist_height_std_mm=float(z.std() * 1000),
        rocking_rms_rad_s=float(np.sqrt(np.mean((angular**2).sum(axis=1)))),
        brief_recontacts_per_s=brief / seconds,
        touchdowns_per_s=float(on.sum()) / seconds,
        tilt_p95_deg=float(np.quantile(np.rad2deg(np.arccos(np.clip(-trace["gravity"][start:, 2], -1, 1))), 0.95)),
    )


def measure_idle_fingers(trace: dict, feet: tuple[int, int]) -> dict:
    """Measure unused joint speeds and fingertip displacement relative to the moving mount."""
    dt = float(trace["dt"])
    start = round(0.5 / dt)
    idle = [i for i in range(5) if i not in feet]
    q = trace["joints"][start:].reshape(-1, 5, 4)[:, idle].astype(np.float64)
    if len(q) < 2:
        return {}
    xyz = trace["sites"][start:, idle] - trace["position"][start:, None]
    world_to_mount = Rotation.from_quat(trace["xyzw"][start:]).inv().as_matrix()
    local = np.einsum("nij,nfj->nfi", world_to_mount, xyz)
    centered = local - local.mean(axis=0)
    return dict(
        idle_digits=idle,
        idle_speed_rad_s=float(np.sqrt(np.mean((np.diff(q, axis=0) / dt) ** 2))),
        idle_tip_rms_mm=(1000 * np.sqrt(np.mean((centered**2).sum(axis=-1), axis=0))).tolist(),
        idle_mean_angles_rad=q.mean(axis=0).tolist(),
        idle_joint_std_max_rad=float(q.std(axis=0).max()),
    )


def measure_five_finger(trace: dict) -> dict:
    """Check sustained load sharing and count reloads with two unloaded and two loaded samples per digit."""
    force = trace["forces"][round(0.5 / float(trace["dt"])) :]
    if len(force) < 4:
        return {"five_active": False, "all_supported": False}
    on, off = force > 0.2, force <= 0.1
    reloads = (off[:-3] & off[1:-2] & on[2:-1] & on[3:]).sum(axis=0)
    duty = on.mean(axis=0)
    share = force.sum(axis=0) / max(float(force.sum()), 1.0e-8)
    # Require participation during each third of the walk, not just at reset.
    sustained = min(block.mean(axis=0).min() for block in np.array_split(on, 3))
    supported = bool(duty.min() >= 0.10 and share.min() >= 0.025 and sustained >= 0.05)
    return dict(
        all_supported=supported,
        five_active=bool(reloads.min() >= 4 and supported),
        mean_tip_z_mm=(trace["sites"][-len(force) :, :, 2].mean(axis=0) * 1000).tolist(),
        loaded_fraction=duty.tolist(),
        load_share=share.tolist(),
        sustained_reloads=reloads.tolist(),
        min_segment_support=float(sustained),
    )


def measure_walking_contact(trace: dict, min_load: float = 0.2, max_swing: float = 0.50) -> dict:
    """Measure per-digit support during motion and after settling at a stop.

    Skip the first 0.5 s. Only two consecutive loaded samples can break a swing. A stop following motion
    must last at least 1 s, including 0.5 s to settle.

    Args:
        trace: Episode with a twist command for every sample.
        min_load: Ground force threshold in newtons.
        max_swing: Maximum unloaded interval in seconds for a participating digit.

    Returns:
        Per-digit duty, load share and longest gap in SDK order. The simultaneous support fraction
        ``stopped_all`` is ``None`` when there is no qualifying stop.
    """
    force = trace["forces"]
    dt = float(trace["dt"])
    moving = (np.abs(trace["command"]) > 1.0e-5).any(axis=1)
    if len(moving) != len(force) or force.shape[1] != 5:
        raise ValueError("Expected five ground loads per twist command")
    n = len(moving)
    moving_mask = moving.copy()
    moving_mask[: round(0.5 / dt)] = False
    loaded = force > min_load
    spans = np.flatnonzero(np.diff(np.r_[False, moving_mask, False])).reshape(-1, 2)
    gaps = np.zeros(5, dtype=np.int64)
    # A one-frame impulse cannot establish sustained support or interrupt a long swing.
    for start, end in spans:
        contact = loaded[start:end]
        adjacent = contact[1:] & contact[:-1]
        supported = np.zeros_like(contact)
        supported[:-1] |= adjacent
        supported[1:] |= adjacent
        for digit in range(5):
            hits = np.flatnonzero(supported[:, digit])
            gaps[digit] = max(gaps[digit], np.diff(np.r_[-1, hits, len(contact)]).max() - 1)
    moving_force = force[moving_mask]
    duty = loaded[moving_mask].sum(0) / max(len(moving_force), 1)
    share = moving_force.sum(0) / max(float(moving_force.sum()), 1.0e-8)
    stop_mask = np.zeros(n, dtype=bool)
    drifts = []
    stops = np.flatnonzero(np.diff(np.r_[False, ~moving, False])).reshape(-1, 2)
    for start, end in stops:
        # No transition at spawn. Consecutive zero commands form one continuous stop.
        settled = start + round(0.5 / dt)
        if start == 0 or end - settled < round(0.5 / dt):
            continue
        stop_mask[settled:end] = True
        pos = trace["position"][settled:end, :2]
        drifts.append(float(np.linalg.norm(pos - pos[0], axis=1).max() * 1000))
    stopped = loaded[stop_mask]
    return {
        "moving_frames": int(moving_mask.sum()),
        "moving_duty": duty.tolist(),
        "load_share": share.tolist(),
        "max_gap_s": (gaps * dt).tolist(),
        "participated": bool(duty.min() >= 0.10 and share.min() >= 0.025 and gaps.max() <= round(max_swing / dt)),
        "stop_count": len(drifts),
        "stopped_frames": len(stopped),
        "stopped_duty": stopped.mean(0).tolist() if len(stopped) else None,
        "stopped_all": float(stopped.all(1).mean()) if len(stopped) else None,
        "stop_drift_mm": drifts,
    }


def measure_biped(trace: dict, pair: str) -> dict:
    """Measure alternating steps, ground contact and unused-finger motion for the chosen pair."""
    feet = FINGER_PAIRS[pair]
    # Tuck poses intentionally change the other twelve joint coordinates.
    support_joints = trace["joints"][0].reshape(5, 4)[list(feet)].reshape(-1)
    body = [trace[k][0] for k in ("position", "xyzw", "linear", "angular")]
    events = [step_events(trace, foot) for foot in feet]
    order = sorted((time, i) for i, steps in enumerate(events) for time, _ in steps)
    alternating = sum(t2 > t1 and i != j for (t1, i), (t2, j) in zip(order, order[1:]))
    support = (trace["forces"][:, feet] > 0.1).sum(axis=1)
    return dict(
        **measure_idle_fingers(trace, feet),
        initial_support_sha256=hashlib.sha256(np.concatenate([*body, support_joints]).tobytes()).hexdigest(),
        pair=pair,
        terminated=bool(trace.get("terminated", False)),
        peak_nonfoot_n=float(trace["nonfoot"].max()),
        steps=[len(steps) for steps in events],
        median_lift_mm=[float(np.median([v for _, v in steps]) * 1000) if steps else 0.0 for steps in events],
        alternation_fraction=alternating / max(len(order) - 1, 1),
        single_support_fraction=float((support == 1).mean()),
        flight_fraction=float((support == 0).mean()),
        last_step_s=[steps[-1][0] * float(trace["dt"]) if steps else 0.0 for steps in events],
    )


def biped_walked(m: dict) -> bool:
    """Require ongoing alternating steps on the designated pair and limit load on all other links."""
    return (
        walked(m)
        and not m["terminated"]
        and m["peak_nonfoot_n"] <= 1.0
        and min(m["steps"]) >= 12
        and m["alternation_fraction"] >= 0.75
        and min(m["last_step_s"]) >= m["seconds"] - 1.0
        and m["single_support_fraction"] >= 0.4
    )


def evaluate_trace(task: str, trace: dict, speed: float, course: bool = False) -> dict:
    """Collect all measurements for a task in one JSON-serializable record.

    For rolls and recovery, ``all_supported`` means that each digit is loaded above 0.2 N in at least half of the
    last 0.5 s. It is reported but not required by ``landed`` or ``recovered``.

    Args:
        task: Task ID whose prefix selects the measurements. The third field of a biped ID names the finger pair.
        trace: Episode in the layout described by this module.
        speed: Forward command [m/s] for a velocity trace without ``command``, otherwise unused.
        course: Whether the episode follows a command schedule, which ``check_motion`` judges by completion alone.

    Returns:
        A record for ``check_motion`` with hashes of the sampled starting state and, for courses, the commands.
    """
    result = metrics(task, trace, speed)
    result.update(measure_smoothness(trace))
    if task.startswith("Velocity"):
        result.update(measure_footwork(trace))
    if task.startswith("Velocity-Biped"):
        result.update(measure_biped(trace, task.split("-")[2]))
        result["walked"] = biped_walked(result)
    elif task.startswith("Velocity"):
        result.update(measure_five_finger(trace))
        if "command" in trace:
            result["five_finger_contact"] = measure_walking_contact(trace)
        result["require_five"] = task.startswith("Velocity-FiveFinger")
    elif task.startswith(("Flip", "Recovery")):
        force = trace["forces"][-round(0.5 / float(trace["dt"])) :]
        duty = (force > 0.2).mean(axis=0)
        result.update(loaded_fraction=duty.tolist(), all_supported=bool(duty.min() >= 0.5))
    if task.startswith(("Velocity-Forward", "Velocity-Smooth", "Velocity-Backward", "Velocity-FiveFinger")):
        result["straight"] = True
    initial = np.concatenate([trace[k][0] for k in ("position", "xyzw", "joints", "linear", "angular")])
    result["initial_state_sha256"] = hashlib.sha256(initial.tobytes()).hexdigest()
    if course:
        result["course"] = True
        result["command_sha256"] = hashlib.sha256(trace["command"].tobytes()).hexdigest()
    return result


def landed(m: dict) -> bool:
    """Require a full roll, stable fingertip support and a recorded, violation-free joint range."""
    return (
        m["timeout"]
        and m.get("joint_limit_steps") == 0
        and abs(m["turns"] - 1.0) < 0.09
        and abs(m["body_axis_turns"] - 1.0) < 0.24
        and m["peak_inversion"] > 0.80
        and m["roll_palm_frames"] > 0
        and m["final_upright"] > 0.92
        and m["final_stance_tips"] >= 2.0
        and m["final_palm_contact"] == 0.0
        and m["final_spin_rad_s"] < 1.5
    )


def recovered(m: dict) -> bool:
    """Check that a hand starting on its side regains a stable fingertip stance."""
    return (
        m["timeout"]
        and m["starting_tilt_deg"] > 90
        and m["final_upright"] > 0.92
        and m["final_height_m"] >= 0.09
        and m["final_stance_tips"] >= 2.0
        and m["final_palm_contact"] == 0
        and m["final_spin_rad_s"] < 1.5
    )


def walked(m: dict) -> bool:
    """Check at least eight seconds of steady-command walking against the commanded speed and direction."""
    vx, vy, yaw = m["command_m_s"], m["lateral_command_m_s"], m["yaw_command_rad_s"]
    if m["seconds"] < 7.99 or m["final_upright"] <= 0.90 or m["palm_contact_fraction"]:
        return False
    if sum(n >= 2 for n in m["tip_touchdowns"]) < 2:
        return False
    duration = m["seconds"]
    turn = m["yaw_rad"]
    if yaw:
        if abs(turn / duration - yaw) > abs(yaw) / 3:
            return False
        if not vx and not vy:
            return m["max_radius_m"] <= 0.15
        return abs(m["mean_forward_m_s"] - vx) <= abs(vx) / 3 and m["max_radius_m"] >= 0.25
    if m.get("straight") and (abs(turn) > np.pi / 6 or abs(m["lateral_m"]) > 0.15):
        return False
    if vy:
        if abs(turn) > np.pi / 6 or abs(m["forward_m"]) > 0.15:
            return False
        distance, actual, target = m["lateral_m"], m["mean_lateral_m_s"], vy
    else:
        distance, actual, target = m["forward_m"], m["mean_forward_m_s"], vx
    return target != 0 and distance / (duration * target) >= 0.625 and abs(actual - target) <= abs(target) / 3


def check_motion(m: dict) -> tuple[str, bool]:
    """Select the task-specific acceptance test and return its result name and pass flag."""
    if m.get("require_five"):
        return "walked", walked(m) and m["five_active"]
    if "pair" in m:
        return "walked", biped_walked(m)
    if m.get("course"):
        return "completed", m["timeout"] and m["seconds"] >= 19.99
    if "command_m_s" in m:
        return "walked", walked(m)
    if "starting_tilt_deg" in m:
        return "recovered", recovered(m)
    return "landed", landed(m)
