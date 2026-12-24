# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Test hand motion scoring on synthetic traces without loading a simulator or a policy."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

from wuji_hand_locolab.utils import locomotion_metrics as scoring

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tools" / "record_hand_rollout.py"
spec = spec_from_file_location("record_hand_rollout", _SCRIPT)
recorder = module_from_spec(spec)
spec.loader.exec_module(recorder)


def rotation(axis, fraction):
    t = np.arange(150) * 0.02
    angle = np.clip(t - 0.5, 0, 1) * (2 * np.pi * fraction)
    q = np.zeros((150, 4))
    q[:, axis] = np.sin(angle / 2)
    q[:, 3] = np.cos(angle / 2)
    q[::3] *= -1  # The same orientation, with an arbitrary change of quaternion sign.
    g = np.zeros((150, 3))
    g[:, 2] = -np.cos(angle)
    g[:, 1 - axis] = (2 * axis - 1) * np.sin(angle)
    return dict(
        dt=0.02,
        timeout=True,
        gravity=g,
        position=np.zeros((150, 3)),
        xyzw=q,
        angular=np.zeros((150, 3)),
        forces=np.ones((150, 5)),
        palm=(t >= 0.8) & (t < 1.2),
    )


@pytest.mark.parametrize("task,axis", [("Flip-Forward-WujiHand2", 1), ("Flip-Side-WujiHand2", 0)])
@pytest.mark.parametrize("fraction", [1.0, -1.0, 0.5, 0.0])
def test_measured_turns(task, axis, fraction):
    metrics = scoring.metrics(task, rotation(axis, fraction), 0.0)
    assert metrics["turns"] == pytest.approx(fraction)
    assert metrics["body_axis_turns"] == pytest.approx(fraction)
    assert scoring.landed(metrics) == (fraction == 1.0)


def test_requires_ground_roll_and_recovery(tmp_path):
    good = scoring.metrics("Flip-Forward-WujiHand2", rotation(1, 1.0), 0.0)
    for bad in (dict(timeout=False), dict(roll_palm_frames=0), dict(final_stance_tips=0), dict(final_palm_contact=1)):
        assert not scoring.landed(good | bad)
        assert not recorder.save_trial_metrics(tmp_path, [good | bad])[1]["landed"]
    assert recorder.save_trial_metrics(tmp_path, [good])[1]["landed"]
    records = [good | {"timeout": False}, good.copy(), good.copy()]
    index, picked = recorder.save_trial_metrics(tmp_path, records)
    assert (index, picked["successes"], picked["trials"]) == (1, 2, 3)
    assert [r["landed"] for r in records] == [False, True, True]


@pytest.mark.parametrize("speed", [0.12, -0.12])
def test_walk_uses_initial_heading_and_requires_support(tmp_path, speed):
    # Facing world +Y, local forward motion has no world X displacement.
    n = 400
    t = 0.02 * np.arange(n)
    forces = np.ones((n, 5))
    forces[1::2, :2] = 0.0
    trace = dict(
        dt=0.02,
        timeout=False,
        gravity=np.tile([0, 0, -1], (n, 1)),
        position=np.column_stack((2.0 - 0.01 * t, speed * t, np.full(n, 0.13))),
        xyzw=np.tile([0, 0, np.sqrt(0.5), np.sqrt(0.5)], (n, 1)),
        linear=np.tile([speed, 0, 0], (n, 1)),
        angular=np.zeros((n, 3)),
        forces=forces,
        palm=np.zeros(n),
        sites=np.zeros((n, 5, 3)),
    )
    good = scoring.metrics("Velocity-Flat-WujiHand2", trace, speed)
    assert good["forward_m"] == pytest.approx(speed * t[-1])
    assert good["lateral_m"] == pytest.approx(0.01 * t[-1])
    assert scoring.walked(good)
    failures = [
        dict(seconds=7.98),
        dict(forward_m=-good["forward_m"]),
        dict(mean_forward_m_s=0.0),
        dict(tip_touchdowns=[10, 1, 0, 0, 0]),
        dict(final_upright=0.7),
        dict(palm_contact_fraction=1 / n),
    ]
    records = [good | bad for bad in failures] + [good]
    index, picked = recorder.save_trial_metrics(tmp_path, records)
    assert (index, picked["successes"], picked["trials"]) == (len(failures), 1, len(records))
    assert [r["walked"] for r in records] == [False] * len(failures) + [True]


@pytest.mark.parametrize(
    "mode,twist",
    [
        ("Forward", (0.12, 0.0, 0.0)),
        ("Backward", (-0.09, 0.0, 0.0)),
        ("Strafe", (0.0, 0.08, 0.0)),
        ("Pivot", (0.0, 0.0, 0.42)),
        ("Arc", (0.10, 0.0, 0.38)),
    ],
)
def test_specialist_commands_and_heading(mode, twist):
    task = f"Velocity-{mode}-WujiHand2"
    for suffix in ("", "-Play"):
        env, agent = recorder.resolve_task_config(task + suffix, "z_rl_cfg_entry_point", overrides=[])
        env.validate()
        runner = agent.to_dict()
        assert runner["algorithm"]["learning_rate"] == 3.0e-4
        assert runner["max_iterations"] == 6001
        assert runner["actor"]["distribution_cfg"]["class_name"] == "GaussianDistribution"
        assert "stochastic" not in runner["actor"]
        assert env.curriculum is None
        assert env.commands.twist.rel_standing_envs == 0.0
        ranges = env.commands.twist.ranges
        assert [ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z] == [(v, v) for v in twist]
    n = 400
    t = 0.02 * np.arange(n)
    angle = 2.9 + twist[2] * t
    zero = np.zeros(n)
    x = np.cumsum(twist[0] * np.cos(angle) - twist[1] * np.sin(angle)) * 0.02
    y = np.cumsum(twist[0] * np.sin(angle) + twist[1] * np.cos(angle)) * 0.02
    trace = recorder.unpack(np.zeros((n, 80)), 0.02, False)
    trace["position"][:, :2] = np.column_stack((x, y))
    trace["xyzw"] = np.column_stack((zero, zero, np.sin(angle / 2), np.cos(angle / 2)))
    trace["gravity"][:, 2] = -1
    trace["command"][:] = twist
    trace["linear"][:, :2] = twist[:2]
    trace["angular"][:, 2] = twist[2]
    trace["forces"][1::2, :2] = 1
    score = scoring.metrics(task, trace, 0.12)
    assert score["yaw_rad"] == pytest.approx(twist[2] * t[-1])
    assert score["planar_mae_m_s"] == 0
    assert scoring.walked(score)
    if twist[2]:
        assert not scoring.walked(score | {"yaw_rad": -score["yaw_rad"]})
    if mode == "Pivot":
        assert not scoring.walked(score | {"max_radius_m": 0.5})
    if mode == "Strafe":
        assert not scoring.walked(score | {"lateral_m": 0.0})


def test_recovery_requires_tilt_then_restored_stance():
    task = "Recovery-Side-WujiHand2"
    cfg, _ = recorder.resolve_task_config(task + "-Play", "z_rl_cfg_entry_point", overrides=[])
    cfg.validate()
    assert cfg.events.reset_base.params["pose_range"]["roll"] == (1.75, 1.95)
    assert cfg.actions.joint_pos.no_load_speed is not None
    trace = rotation(0, 0)
    trace["position"][:, 2] = 0.132
    trace["gravity"][0] = (0.0, -0.96, 0.28)
    score = scoring.metrics(task, trace, 0)
    assert scoring.recovered(score)
    for bad in (dict(starting_tilt_deg=3.0), dict(final_stance_tips=1.0), dict(final_palm_contact=0.1)):
        assert not scoring.recovered(score | bad)


def test_course_is_reproducible_and_only_scores_completed_episodes():
    a = recorder.command_course(256, 31415)
    np.testing.assert_array_equal(a, recorder.command_course(256, 31415))
    assert a.shape == (4, 256, 3)
    assert ((a >= [-0.18, -0.14, -0.45]) & (a <= [0.24, 0.14, 0.45])).all()
    assert (a == 0).all(axis=2).any()
    assert not np.array_equal(a, recorder.command_course(256, 42))
    good = {"course": True, "timeout": True, "seconds": 20.0}
    assert scoring.check_motion(good) == ("completed", True)
    assert scoring.check_motion(good | {"timeout": False}) == ("completed", False)
    assert scoring.check_motion(good | {"seconds": 8}) == ("completed", False)


def test_omni_uses_full_ranges_without_overwriting_the_flat_curriculum():
    for name, speed, scheduled in (("Omni", 0.24, False), ("Flat", 0.18, True)):
        cfg, _ = recorder.resolve_task_config(f"Velocity-{name}-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
        cfg.validate()
        assert cfg.commands.twist.ranges.lin_vel_x[1] == speed
        assert cfg.commands.twist.rel_standing_envs == 0.15
        assert (cfg.curriculum is not None) == scheduled


def test_inset_uses_initial_heading_and_one_scale_for_both_axes():
    q = np.array([[0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]])
    trace = {"xyzw": q, "position": np.array([[2, 1, 0], [2, 2, 0], [1, 2, 0]])}
    path, scale = recorder.plan_view(trace)
    assert scale == pytest.approx(152.0)
    np.testing.assert_array_equal(np.diff(path, axis=0), [[152, 0], [0, -152]])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recorder.draw_path(frame, path, scale, 2, 0.0, np.array([0.1, 0.0, 0.25]))
    assert frame[84:345, 1035:1257].any()


@pytest.mark.parametrize("pair,feet", [("IM", [1, 2]), ("MR", [2, 3])])
def test_biped_scoring_requires_lift_and_alternation(pair, feet):
    n = 400
    trace = recorder.unpack(np.zeros((n, 81)), 0.02, False)
    trace["xyzw"][:, 3] = 1
    trace["gravity"][:, 2] = -1
    trace["command"][:, 1] = trace["linear"][:, 1] = 0.11
    trace["position"][:, 1] = np.arange(n) * 0.02 * 0.11
    for phase, f in enumerate(feet):
        loaded = (np.arange(n) + phase * 6) % 12 < 7
        trace["forces"][loaded, f] = 4.0
        trace["sites"][~loaded, f, 2] = 0.008
    task = f"Velocity-Biped-{pair}-WujiHand2"
    result = scoring.evaluate_trace(task, trace, 0.0)
    assert result["walked"]
    assert result["alternation_fraction"] == 1
    assert min(result["steps"]) >= 32
    assert not scoring.biped_walked(dict(result, lateral_m=0))
    assert not scoring.biped_walked(dict(result, last_step_s=[3.2, 4.5]))
    trace["nonfoot"][12] = 1.01
    assert not scoring.evaluate_trace(task, trace, 0.0)["walked"]
    trace["nonfoot"][:] = 0
    trace["sites"][:] = 0.0001
    assert not scoring.evaluate_trace(task, trace, 0.0)["walked"]


def test_footwork_counts_only_complete_short_unloads():
    trace = rotation(0, 0.0)
    trace["forces"][:26, 0] = 0
    trace["forces"][30, 1] = 0
    trace["forces"][33:35, 1] = 0
    trace["forces"][35:38, 2] = 0
    trace["forces"][-1, 3] = 0
    m = scoring.measure_footwork(trace)
    assert m["brief_recontacts_per_s"] == pytest.approx(2 / (124 * 0.02))
    assert m["touchdowns_per_s"] == pytest.approx(4 / (124 * 0.02))
    assert m["wrist_height_std_mm"] == m["rocking_rms_rad_s"] == m["tilt_p95_deg"] == 0


def test_five_finger_requires_sustained_load_after_release():
    trace = recorder.unpack(np.zeros((400, 80)), 0.02, False)
    trace["xyzw"][:, 3] = 1
    trace["gravity"][:, 2] = -1
    trace["command"][:, 0] = trace["linear"][:, 0] = 0.12
    trace["position"][:, 0] = np.arange(400) * 0.02 * 0.12
    t = np.arange(400)
    trace["forces"][:] = ((t[:, None] + 3 * np.arange(5)) % 15 < 8) * 1.4

    def passed():
        m = scoring.evaluate_trace("Velocity-FiveFinger-WujiHand2", trace, 0.12)
        return scoring.check_motion(m)[1]

    assert passed()
    for single in (np.ones(400), t % 2, 0.15 * (t % 12 < 7), (t < 240) * (t % 14 < 9)):
        trace["forces"][:, 4] = single
        assert not passed()


def test_idle_finger_positions_ignore_rigid_wrist_motion():
    trace = recorder.unpack(np.zeros((400, 81)), 0.02, False)
    angle = np.arange(400) * 0.1
    trace["xyzw"][:, 2:] = np.stack((np.sin(angle / 2), np.cos(angle / 2)), axis=1)
    trace["position"][:, 0] = angle
    trace["sites"][:] = (
        trace["position"][:, None]
        + 0.1 * np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=1)[:, None]
    )
    trace["joints"][:, 4:12] = angle[:, None]
    result = scoring.measure_idle_fingers(trace, (1, 2))
    assert result["idle_speed_rad_s"] == 0
    assert max(result["idle_tip_rms_mm"]) < 0.0001
    trace["joints"][:, 0] = angle
    assert scoring.measure_idle_fingers(trace, (1, 2))["idle_speed_rad_s"] > 1
    trace["command"][:, 1] = 0.11
    assert scoring.metrics("Velocity-Biped-IM-WujiHand2", trace, 0.0)["command_axis_mae_m_s"] == pytest.approx(0.11)


def test_support_and_repeated_liftoff_are_distinct():
    trace = recorder.unpack(np.zeros((400, 80)), 0.02, False)
    trace["forces"][:] = 1.0
    m = scoring.measure_five_finger(trace)
    assert m["all_supported"] and not m["five_active"]
    trace["forces"][265:, 2] = 0.0
    assert not scoring.measure_five_finger(trace)["all_supported"]


def test_initial_support_digest_excludes_only_the_three_free_fingers():
    trace = recorder.unpack(np.zeros((400, 81)), 0.02, False)
    trace["xyzw"][:, 3] = 1.0
    trace["gravity"][:, 2] = -1.0
    trace["command"][:, 1] = 0.11

    def signature():
        m = scoring.evaluate_trace("Velocity-Biped-IM-Curl-WujiHand2", trace, 0.11)
        return m["initial_support_sha256"], m["initial_state_sha256"]

    initial, full = signature()
    trace["joints"][0, 0] = 0.4
    support, changed = signature()
    assert support == initial and full != changed
    trace["joints"][0, 5] = 0.1
    assert signature()[0] != initial


def test_five_finger_support_counts_pivot_and_only_real_stops():
    forces = np.ones((350, 5))
    command = np.zeros((350, 3))
    command[100:250, 2] = 0.42
    forces[100:160, 2] = 0
    forces[130, 2] = 1
    forces[250:275] = 0
    trace = dict(forces=forces, command=command, position=np.zeros((350, 3)), dt=0.02)
    m = scoring.measure_walking_contact(trace)
    assert m["stop_count"] == 1 and m["stopped_frames"] == 75 and m["stopped_all"] == 1
    assert m["moving_frames"] == 150 and m["max_gap_s"][2] == 1.2 and not m["participated"]
    forces[300, 3] = 0.0
    assert scoring.measure_walking_contact(trace)["stopped_all"] < 1
