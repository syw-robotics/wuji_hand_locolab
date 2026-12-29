# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Test hand motion scoring on synthetic traces without loading a simulator or a policy."""

import numpy as np
import pytest

from wuji_hand_locolab.utils.locomotion import metrics as scoring
from wuji_hand_locolab.utils.locomotion import rollout as recorder


def test_course_file_repeats_each_segment_at_the_control_rate(tmp_path):
    path = tmp_path / "course.csv"
    path.write_text("duration_s,vx_m_s,vy_m_s,yaw_rad_s\n0.04,0.1,0,0\n19.96,0,-0.08,0.3\n")
    commands = recorder.load_command_course(path, count=2, dt=0.02)
    assert commands.shape == (1000, 2, 3) and commands.dtype == np.float32
    np.testing.assert_array_equal(commands[:, 0], commands[:, 1])
    np.testing.assert_allclose(commands[[0, 1, 2, -1], 0], [[0.1, 0, 0]] * 2 + [[0, -0.08, 0.3]] * 2)


@pytest.mark.parametrize("row", ["20,0,nan,0", "20,0,0", "19,0,0,0", "0,0,0,0\n20,0,0,0", "0.01,0,0,0\n19.99,0,0,0"])
def test_course_file_rejects_invalid_commands(tmp_path, row):
    path = tmp_path / "course.csv"
    path.write_text(f"duration_s,vx_m_s,vy_m_s,yaw_rad_s\n{row}\n")
    with pytest.raises(ValueError):
        recorder.load_command_course(path, count=1, dt=0.02)


def walking_trace(n, biped=False):
    """Build a zeroed velocity trace with the same column names as the sampler."""
    layout = dict(
        position=3, xyzw=4, joints=20, gravity=3, linear=3, angular=3, forces=5, palm=1, action=20, sites=15, command=3
    )
    if biped:
        layout["nonfoot"] = 1
    states = np.zeros((n, 1, sum(layout.values())))
    return recorder.first_episodes(states, np.zeros((n, 1, 2), dtype=bool), layout, 0.02)[0]


@pytest.mark.parametrize("extra", [{}, {"command": 3}, {"command": 3, "nonfoot": 1}])
def test_first_episodes_keep_sample_order_and_independent_reset_times(extra):
    layout = dict(position=3, sites=15, palm=1, **extra)
    states = np.arange(3 * 2 * sum(layout.values()), dtype=np.float32).reshape(3, 2, -1)
    ends = np.zeros((3, 2, 2), dtype=bool)
    ends[1, 0, 0] = True
    ends[2, 1] = True
    states[2, 0] = np.nan  # Already in the next episode.
    early, full = recorder.first_episodes(states, ends, layout, 0.02)
    assert early["terminated"] and not early["timeout"]
    assert full["timeout"] and not full["terminated"]
    for i, trace in enumerate((early, full)):
        n = 2 + i
        assert trace["sites"].shape == (n, 5, 3) and trace["palm"].shape == (n,)
        columns = [trace[key].reshape(n, -1) for key in layout]
        np.testing.assert_array_equal(np.concatenate(columns, axis=1), states[:n, i])
    states[2, 1, -1] = np.nan
    valid, failed = recorder.first_episodes(states, ends, layout, 0.02)
    assert not valid["non_finite"]
    assert failed["non_finite"] and failed["terminated"] and not failed["timeout"]
    assert len(failed["sites"]) == 2
    states[0, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        recorder.first_episodes(states, ends, layout, 0.02)


def test_first_step_solver_fault_keeps_the_reset_pose_and_counts_a_failure():
    layout = dict(position=3, sites=15, palm=1, joint_margin=20, peak_speed_ratio=20, above_no_load_fraction=20)
    states = np.zeros((2, 2, sum(layout.values())))
    states[0, 0, -25] = np.nan
    ends = np.zeros((2, 2, 2), dtype=bool)
    ends[1] = True
    bad, good = recorder.first_episodes(states, ends, layout, 0.02)
    assert bad["non_finite"] and bad["terminated"] and not bad["timeout"]
    assert len(bad["position"]) == 1 and "joint_margin" not in bad
    assert all(np.isfinite(v).all() for v in bad.values())
    assert good["timeout"] and not good["non_finite"] and "joint_margin" in good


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
        roll_axis=np.array(axis),
        joint_margin=np.full((150, 20), 0.1),
        position=np.zeros((150, 3)),
        xyzw=q,
        angular=np.zeros((150, 3)),
        forces=np.ones((150, 5)),
        palm=(t >= 0.8) & (t < 1.2),
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("fraction", [1.0, -1.0, 0.5, 0.0])
def test_measured_turns(axis, fraction):
    task = "Flip-WujiHand2"
    metrics = scoring.metrics(task, rotation(axis, fraction))
    assert metrics["turns"] == pytest.approx(fraction)
    assert metrics["body_axis_turns"] == pytest.approx(fraction)
    assert scoring.landed(metrics) == (fraction == 1.0)


def test_roll_without_joint_samples_cannot_pass():
    trace = rotation(1, 1.0)
    del trace["joint_margin"]
    result = scoring.metrics("Flip-WujiHand2", trace)
    assert result["turns"] == pytest.approx(1.0)
    assert not scoring.landed(result)


def test_requires_ground_roll_and_recovery(tmp_path):
    good = scoring.metrics("Flip-WujiHand2", rotation(1, 1.0))
    for bad in (dict(timeout=False), dict(roll_palm_frames=0), dict(final_stance_tips=0), dict(final_palm_contact=1)):
        assert not scoring.landed(good | bad)
        assert not recorder.save_trial_metrics(tmp_path, [good | bad])[1]["landed"]
    assert recorder.save_trial_metrics(tmp_path, [good])[1]["landed"]
    records = [good | {"timeout": False}, good.copy(), good.copy()]
    index, picked = recorder.save_trial_metrics(tmp_path, records)
    assert (index, picked["successes"], picked["trials"]) == (1, 2, 3)
    assert [r["landed"] for r in records] == [False, True, True]


@pytest.mark.parametrize("axis", [0, 1])
def test_roll_rejects_a_limit_violation_between_video_frames(axis, tmp_path):
    task = "Flip-WujiHand2"
    trace = rotation(axis, 1.0)
    trace.update(
        linear=np.zeros((150, 3)),
        joints=np.zeros((150, 20)),
        action=np.ones((150, 20)),
    )
    trace["action"][0, :2] = [-2.0, 2.0]
    trace["peak_speed_ratio"] = np.full((150, 20), 1.5)
    trace["above_no_load_fraction"] = np.full((150, 20), 1 / 20)
    trace["action"][1, :2] = [-0.95, 0.94]
    trace["joint_margin"][30, 5] = 0.0
    good = scoring.evaluate_trace(task, trace)
    assert good["action_clip_fraction"] == pytest.approx(2 / 3000)
    assert good["peak_speed_ratio"] == 1.5
    assert good["action_near_limit_fraction"] == pytest.approx(2999 / 3000)
    assert good["above_no_load_fraction"] == pytest.approx(1 / 20)
    assert good["joint_limit_steps"] == 0
    assert good["first_joint_limit_step"] is None
    # Two simultaneous excursions still count as one affected control interval.
    trace["joint_margin"][30, 5:7] = np.deg2rad([-5.37, -0.1])
    bad = scoring.evaluate_trace(task, trace)
    assert bad["min_joint_margin_deg"] == pytest.approx(-5.37)
    assert bad["joint_limit_steps"] == 1
    assert bad["min_margin_joint_index"] == 5
    assert bad["first_joint_limit_step"] == bad["min_margin_step"] == 30
    trace["joint_margin"][0, 2] = -0.01
    earlier = scoring.evaluate_trace(task, trace)
    assert earlier["first_joint_limit_step"] == 0
    assert earlier["min_margin_step"] == 30
    assert earlier["joint_limit_steps"] == 2
    index, result = recorder.save_trial_metrics(tmp_path, [bad, good])
    assert index == 1 and result["successes"] == 1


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
        command=np.tile([speed, 0, 0], (n, 1)),
        angular=np.zeros((n, 3)),
        forces=forces,
        palm=np.zeros(n),
        sites=np.zeros((n, 5, 3)),
    )
    good = scoring.metrics("Velocity-Omni-WujiHand2", trace)
    assert good["forward_m"] == pytest.approx(speed * t[-1])
    assert good["lateral_m"] == pytest.approx(0.01 * t[-1])
    assert scoring.walked(good)
    assert not scoring.walked(good | {"terminated": True})
    good["five_active"] = True
    failures = [
        dict(seconds=7.98),
        dict(forward_m=-good["forward_m"]),
        dict(mean_forward_m_s=0.0),
        dict(lateral_m=0.16),
        dict(yaw_rad=0.55),
        dict(five_active=False),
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
        ("Tight arc", (0.05, 0.0, 0.45)),
        ("Diagonal", (-0.1, 0.07, 0.0)),
        ("Lateral arc", (0.0, -0.1, -0.38)),
    ],
)
def test_omni_commands_in_initial_heading_frame(mode, twist):
    task = "Velocity-Omni-WujiHand2"
    n = 400
    t = 0.02 * np.arange(n)
    angle = 2.9 + twist[2] * t
    zero = np.zeros(n)
    x = np.cumsum(twist[0] * np.cos(angle) - twist[1] * np.sin(angle)) * 0.02
    y = np.cumsum(twist[0] * np.sin(angle) + twist[1] * np.cos(angle)) * 0.02
    trace = walking_trace(n)
    trace["position"][:, :2] = np.column_stack((x, y))
    trace["xyzw"] = np.column_stack((zero, zero, np.sin(angle / 2), np.cos(angle / 2)))
    trace["gravity"][:, 2] = -1
    trace["command"][:] = twist
    trace["linear"][:, :2] = twist[:2]
    trace["angular"][:, 2] = twist[2]
    trace["forces"][1::2, :2] = 1
    score = scoring.metrics(task, trace)
    assert score["yaw_rad"] == pytest.approx(twist[2] * t[-1])
    assert score["planar_mae_m_s"] == 0
    assert scoring.walked(score)
    if twist[2]:
        assert not scoring.walked(score | {"yaw_rad": -score["yaw_rad"]})
    if mode == "Pivot":
        assert not scoring.walked(score | {"max_radius_m": 0.5})
    if mode == "Strafe":
        assert not scoring.walked(score | {"lateral_m": 0.0})


def test_tracking_in_motion_counts_initial_steps_and_pivots_without_idle_frames():
    trace = walking_trace(100)
    trace["xyzw"][:, 3] = 1.0
    task = "Velocity-Omni-WujiHand2"
    score = scoring.metrics(task, trace)
    assert score["command_axis_mae_m_s"] is None
    assert score["moving_planar_mae_m_s"] is None and score["moving_yaw_mae_rad_s"] is None
    trace["action"] = np.zeros((100, 20))
    trace["action"][50:] = 1.1
    trace["command"][:25, 0] = -0.1
    trace["command"][25:50, 2] = 0.3
    score = scoring.metrics(task, trace)
    assert score["planar_mae_m_s"] == pytest.approx(0.025)
    assert score["yaw_mae_rad_s"] == pytest.approx(0.075)
    assert score["action_clip_fraction"] == pytest.approx(0.5)
    assert score["moving_action_clip_fraction"] == 0.0
    assert score["command_axis_mae_m_s"] == pytest.approx(0.1)
    assert score["moving_planar_mae_m_s"] == pytest.approx(0.05)
    assert score["moving_yaw_mae_rad_s"] == pytest.approx(0.15)


def test_stationary_command_requires_all_five_digits_after_settling():
    trace = walking_trace(400)
    trace["xyzw"][:, 3] = 1.0
    trace["gravity"][:, 2] = -1.0
    trace["forces"][25:] = 1.0
    task = "Velocity-Omni-WujiHand2"
    assert scoring.check_motion(scoring.evaluate_trace(task, trace)) == ("stood", True)
    score = scoring.evaluate_trace(task, trace)
    for change in (dict(terminated=True), dict(max_radius_m=0.4), dict(yaw_rad=0.3)):
        assert scoring.check_motion(score | change) == ("stood", False)
    # The standing controller holds still up to and including 1e-5.
    assert scoring.check_motion(score | {"yaw_command_rad_s": 1.0e-5}) == ("stood", True)
    assert scoring.check_motion(score | {"yaw_command_rad_s": 1.1e-5})[0] == "walked"
    trace["forces"][100, 4] = 0.0
    assert scoring.check_motion(scoring.evaluate_trace(task, trace)) == ("stood", False)


def test_recovery_requires_tilt_then_restored_stance():
    task = "Recovery-Side-WujiHand2"
    trace = rotation(0, 0)
    trace["position"][:, 2] = 0.132
    trace["gravity"][0] = (0.0, -0.96, 0.28)
    score = scoring.metrics(task, trace)
    assert scoring.recovered(score)
    for bad in (dict(starting_tilt_deg=3.0), dict(final_stance_tips=1.0), dict(final_palm_contact=0.1)):
        assert not scoring.recovered(score | bad)


def test_course_only_scores_completed_episodes():
    good = {"course": True, "timeout": True, "seconds": 20.0}
    assert scoring.check_motion(good) == ("completed", True)
    assert scoring.check_motion(good | {"timeout": False}) == ("completed", False)
    assert scoring.check_motion(good | {"seconds": 8}) == ("completed", False)


def test_inset_uses_initial_heading_and_one_scale_for_both_axes():
    pytest.importorskip("cv2")
    from wuji_hand_locolab.utils.locomotion import video

    q = np.array([[0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]])
    trace = {"xyzw": q, "position": np.array([[2, 1, 0], [2, 2, 0], [1, 2, 0]])}
    path, scale = video.plan_view(trace)
    assert scale == pytest.approx(152.0)
    np.testing.assert_array_equal(np.diff(path, axis=0), [[152, 0], [0, -152]])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    video.draw_path(frame, path, scale, 2, 0.0, np.array([0.1, 0.0, 0.25]))
    assert frame[84:345, 1035:1257].any()


@pytest.mark.parametrize("pair,feet", [("IM", [1, 2]), ("MR", [2, 3])])
def test_biped_scoring_requires_lift_and_alternation(pair, feet):
    n = 400
    trace = walking_trace(n, biped=True)
    trace["xyzw"][:, 3] = 1
    trace["gravity"][:, 2] = -1
    trace["command"][:, 1] = trace["linear"][:, 1] = 0.11
    trace["position"][:, 1] = np.arange(n) * 0.02 * 0.11
    for phase, f in enumerate(feet):
        loaded = (np.arange(n) + phase * 6) % 12 < 7
        trace["forces"][loaded, f] = 4.0
        trace["sites"][~loaded, f, 2] = 0.008
    task = "Velocity-Biped-WujiHand2"
    trace["pair"] = np.array(pair)
    result = scoring.evaluate_trace(task, trace)
    assert result["walked"]
    assert result["alternation_fraction"] == 1
    assert min(result["steps"]) >= 32
    assert not scoring.biped_walked(dict(result, lateral_m=0))
    assert not scoring.biped_walked(dict(result, last_step_s=[3.2, 4.5]))
    trace["nonfoot"][12] = 1.01
    assert not scoring.evaluate_trace(task, trace)["walked"]
    trace["nonfoot"][:] = 0
    trace["sites"][:] = 0.0001
    assert not scoring.evaluate_trace(task, trace)["walked"]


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
    trace = walking_trace(400)
    trace["xyzw"][:, 3] = 1
    trace["gravity"][:, 2] = -1
    trace["command"][:, 0] = trace["linear"][:, 0] = 0.12
    trace["position"][:, 0] = np.arange(400) * 0.02 * 0.12
    t = np.arange(400)
    trace["forces"][:] = ((t[:, None] + 3 * np.arange(5)) % 15 < 8) * 1.4

    def passed():
        m = scoring.evaluate_trace("Velocity-Omni-WujiHand2", trace)
        return scoring.check_motion(m)[1]

    assert passed()
    for single in (np.ones(400), t % 2, 0.15 * (t % 12 < 7), (t < 240) * (t % 14 < 9)):
        trace["forces"][:, 4] = single
        assert not passed()


def test_idle_finger_positions_ignore_rigid_wrist_motion():
    trace = walking_trace(400, biped=True)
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
    assert scoring.metrics("Velocity-Biped-WujiHand2", trace)["command_axis_mae_m_s"] == pytest.approx(0.11)


def test_support_and_repeated_liftoff_are_distinct():
    trace = walking_trace(400)
    trace["forces"][:] = 1.0
    m = scoring.measure_five_finger(trace)
    assert m["all_supported"] and not m["five_active"]
    trace["forces"][265:, 2] = 0.0
    assert not scoring.measure_five_finger(trace)["all_supported"]


def test_initial_support_digest_excludes_only_the_three_free_fingers():
    trace = walking_trace(400, biped=True)
    trace["xyzw"][:, 3] = 1.0
    trace["gravity"][:, 2] = -1.0
    trace["command"][:, 1] = 0.11

    trace["pair"] = np.array("IM")

    def signature():
        m = scoring.evaluate_trace("Velocity-Biped-WujiHand2", trace)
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
    # Resuming after 1 s leaves 25 scored frames. One frame less does not count as a stop.
    for resume, count in ((300, 1), (299, 0)):
        command[resume:, 2] = 0.42
        m = scoring.measure_walking_contact(trace)
        assert m["stop_count"] == count and m["stopped_frames"] == 25 * count
    assert m["stopped_all"] is None and m["stopped_duty"] is None


@pytest.mark.parametrize("lift", [25, 26, 274, 275])
def test_half_second_swing_is_allowed_next_to_a_stop_or_the_skipped_start(lift):
    trace = walking_trace(350)
    trace["command"][:300, 0] = 0.1
    trace["forces"][:] = 1.0
    trace["forces"][lift : lift + 25, 2] = 0.0
    m = scoring.measure_walking_contact(trace)
    assert m["max_gap_s"][2] == 0.5 and m["participated"]
    trace["forces"][100:126, 1] = 0.0
    assert not scoring.measure_walking_contact(trace)["participated"]


@pytest.mark.parametrize("load,frames,passed", [(1.0, 3, True), (2.0, 2, False), (0.25, 8, False)])
def test_participation_requires_both_contact_time_and_load_share(load, frames, passed):
    trace = walking_trace(400)
    trace["command"][:, 0] = 0.1
    trace["forces"][:] = 1.0
    trace["forces"][:, 3] = load * (np.arange(400) % 25 < frames)
    m = scoring.measure_walking_contact(trace)
    assert max(m["max_gap_s"]) <= 0.5 and m["participated"] == passed


def test_jump_requires_whole_hand_flight_com_rise_and_stable_landing():
    trace = walking_trace(90)
    trace.update(launch=np.array([0.0, 0.0]), com=np.zeros((90, 3)), ground_load=np.ones((90, 1)), timeout=True)
    trace["gravity"][:, 2] = -1.0
    trace["position"][:, 2] = 0.132
    trace["xyzw"][:, 3] = 1.0
    trace["forces"][:] = 1.0
    trace["joint_margin"] = np.full((90, 20), 0.1)
    trace["forces"][32:40] = 0.0
    trace["sites"][32:40, :, 2] = 0.035
    trace["ground_load"][32:40] = 0.0
    t = np.arange(9) * 0.02
    trace["com"][31:40, 2] = 4.905 * t * (0.16 - t)

    def score():
        return scoring.metrics("Jump-WujiHand2", trace)

    result = score()
    assert scoring.check_motion(result) == ("jumped", True)
    assert result["air_time_s"] == pytest.approx(0.16)
    assert not scoring.jumped(dict(result, peak_min_tip_m=0.006))
    assert not scoring.jumped(dict(result, air_lateral_m=0.11))
    assert not scoring.jumped(dict(result, air_forward_m=0.08))
    assert not scoring.jumped(dict(result, air_yaw_deg=64.0))
    assert not scoring.jumped(dict(result, stable_landing=False))
    assert not scoring.jumped(dict(result, joint_limit_steps=1))
    assert not scoring.jumped(dict(result, palm_contact_frames=1))
    assert not scoring.jumped(dict(result, launch_forward_m_s=0.70))
    assert not scoring.jumped(dict(result, launch_yaw_rad_s=7.0))
    trace["ground_load"][35:37] = 1.0
    assert not scoring.jumped(score())
    trace["ground_load"][32:40] = 0.0
    trace["com"][:] = 0
    assert not scoring.jumped(score())


def test_push_requires_cube_progress_and_limits_lateral_drift():
    trace = walking_trace(200)
    trace["gravity"][:, 2] = -1.0
    trace["xyzw"][:, 3] = 1.0
    trace["position"][:, 0] = np.linspace(0, 0.4, 200)
    trace["command"][:, 0] = 0.14
    trace["cube_position"] = np.zeros((200, 3))
    trace["joint_margin"] = np.full((200, 20), 0.1)
    trace["timeout"] = True

    def score():
        return scoring.check_motion(scoring.evaluate_trace("Push-Cube-WujiHand2", trace))

    assert score() == ("pushed", False)
    trace["cube_position"][:, 0] = trace["position"][:, 0] + 0.2
    assert score() == ("pushed", True)
    trace["cube_position"][100, 1] = 0.2
    assert score() == ("pushed", False)


def test_balance_requires_two_timed_cycles_without_falling_or_losing_support():
    t = np.arange(150) * 0.02
    phase = (t - 0.5).clip(0, 2) * 2 * np.pi
    pos = np.zeros((len(t), 3))
    pos[:, 2] = 0.14 - 0.065 * (1 - np.cos(phase)) / 2
    trace = dict(
        motion="dip",
        dt=0.02,
        gravity=np.zeros_like(pos),
        position=pos,
        forces=np.ones((len(t), 5)),
        palm=np.zeros(len(t)),
    )
    result = dict(timeout=True, joint_limit_steps=0, final_upright=1, final_spin_rad_s=0, displacement_m=[0, 0, 0])
    result.update(scoring.measure_balance(trace))
    assert scoring.check_motion(result) == ("balanced", True)
    for change in (
        dict(joint_limit_steps=1),
        dict(supported_fraction=0.7),
        dict(palm_contact_frames=1),
        dict(displacement_m=[0.6, 0, 0]),
    ):
        assert scoring.check_motion(result | change) == ("balanced", False)
    pos[t > 1.5, 2] = 0.14
    assert scoring.check_motion(result | scoring.measure_balance(trace)) == ("balanced", False)


def test_segments_include_transition_and_exclusive_end():
    from wuji_hand_locolab.utils.locomotion.metrics import command_segments

    trace = {
        "command": np.array([[0.1, 0, 0], [-0.1, 0, 0], [-0.1, 0, 0]]),
        "linear": np.array([[0.1, 0, 0], [0.1, 0, 0], [-0.1, 0, 0]]),
        "angular": np.zeros((3, 3)),
    }
    first, second = command_segments(trace)
    assert (first["first"], first["last"], second["first"], second["last"]) == (0, 1, 1, 3)
    assert second["abs_error"][0] == pytest.approx(0.1)
    assert second["wrong_sign"][0] == 0.5
