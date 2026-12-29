# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve all training and playback presets without starting the simulator."""

from pathlib import Path
from xml.etree import ElementTree

import gymnasium as gym
import numpy as np
import pytest

from isaaclab_tasks.utils.hydra import resolve_task_config

import locolab.tasks  # noqa: F401
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.utils.locomotion.rollout import command_course, load_command_course, registered_tasks


@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_walking_action_filter(suffix):
    task = f"Velocity-Omni-WujiHand2{suffix}"
    env, runner = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=[])
    assert runner.experiment_name == "wuji_hand2_omni"
    assert env.actions.joint_pos.alpha == 0.5
    assert env.actions.joint_pos.joint_names == JOINT_NAMES
    assert env.rewards.track_lin_vel_xy_exp.func is loco_mdp.track_lin_vel_xy_exp
    assert env.rewards.track_ang_vel_z_exp.func is loco_mdp.track_ang_vel_z_exp
    assert env.rewards.action_rate_l2.weight < 0


@pytest.mark.parametrize("task", registered_tasks())
@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_native_zrl_registration(task, suffix):
    from z_rl.adaptor.isaaclab import ZRlOnPolicyRunnerCfg

    from isaaclab_newton.envs.mdp import solver_fault, zero_reward_on_solver_fault

    name = task + suffix
    spec = gym.spec(name)
    assert spec.kwargs["env_cfg_entry_point"].startswith("wuji_hand_locolab.")
    assert spec.kwargs["z_rl_cfg_entry_point"].startswith("wuji_hand_locolab.")
    env, runner = resolve_task_config(name, "z_rl_cfg_entry_point", overrides=[])
    env.validate()
    runner.validate()
    assert type(env).__name__.startswith("WujiHand2")
    assert isinstance(runner, ZRlOnPolicyRunnerCfg)
    assert not runner.resume
    assert env.terminations.time_out.func is loco_mdp.time_out
    assert any(term.func is solver_fault for term in vars(env.terminations).values() if term is not None)
    assert next(reversed(vars(env.rewards))) == "solver_fault"
    assert env.rewards.solver_fault.func is zero_reward_on_solver_fault and env.rewards.solver_fault.weight != 0
    assert env.rewards.action_rate_l2.func is loco_mdp.action_rate_l2
    assert runner.algorithm.optimizer == "adam"
    assert not runner.algorithm.symmetry_augmentation
    assert runner.num_steps_per_env % runner.algorithm.num_mini_batches == 0


def test_locomotion_registry_contains_only_training_objectives():
    tasks = {
        "Velocity-Omni-WujiHand2",
        "Velocity-Biped-WujiHand2",
        "Flip-WujiHand2",
        "Jump-WujiHand2",
        "Balance-WujiHand2",
        "Push-Cube-WujiHand2",
        "Recovery-Side-WujiHand2",
    }
    assert set(registered_tasks()) == tasks
    prefix = "wuji_hand_locolab.tasks.manager_based.locomotion."
    ids = {spec.id for spec in gym.registry.values() if str(spec.kwargs.get("env_cfg_entry_point")).startswith(prefix)}
    assert ids == tasks | {task + "-Play" for task in tasks}
    for task in tasks:
        key = "z_rl_cfg_entry_point"
        assert gym.spec(task).kwargs[key] == gym.spec(task + "-Play").kwargs[key]


@pytest.mark.parametrize("play", [False, True])
def test_cube_still_resolves_with_a_fixed_hand_after_locomotion(play):
    """A locomotion configuration must never change the existing manipulation task."""
    from locolab.utils.viewer.assets import robot_mjcf_path

    suffix = "-Play" if play else ""
    entry = "z_rl_cfg_entry_point"
    resolve_task_config(f"Velocity-Omni-WujiHand2{suffix}", entry, overrides=[])
    cube, runner = resolve_task_config(f"Reorient-Cube-WujiHand2{suffix}", entry, overrides=[])
    cube.validate()
    assert runner.experiment_name == "wuji_hand2_cube_reorient"
    assert cube.scene.num_envs == (10 if play else 8192)
    xml = ElementTree.parse(robot_mjcf_path(cube.scene.robot))
    assert not xml.findall(".//joint[@type='free']")
    assert not xml.findall(".//freejoint")


@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_recovery_reset(suffix):
    task = "Recovery-Side-WujiHand2"
    cfg, _ = resolve_task_config(task + suffix, "z_rl_cfg_entry_point", overrides=[])
    cfg.validate()
    assert cfg.events.reset_base.params["pose_range"]["roll"] == (1.75, 1.95)
    assert cfg.actions.joint_pos.no_load_speed is not None


@pytest.mark.parametrize(
    "overrides,forward,yaw,directory",
    [([], 0.0, 0.0, "jump"), (["presets=long"], 0.7, 0.0, "long_jump"), (["presets=turn"], 0.0, 7.0, "jump_turn")],
)
@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_jump_targets_and_checkpoint_isolation(overrides, forward, yaw, directory, suffix, tmp_path):
    from isaaclab.utils.io import dump_yaml

    cfg, runner = resolve_task_config(f"Jump-WujiHand2{suffix}", "z_rl_cfg_entry_point", overrides=overrides)
    cfg.validate()
    assert runner.experiment_name == f"wuji_hand2_{directory}"
    assert cfg.rewards.launch.params == {
        "forward": forward,
        "yaw": yaw,
        "progress": 4.0 if forward else 0.0,
        "heading_only": True,
    }
    assert not cfg.rewards.flight.params["require_flight"]
    assert cfg.terminations.unsupported is None
    assert cfg.terminations.palm_contact is not None
    assert cfg.scene.ground_contact.prim_path.endswith("/r_.*")
    assert getattr(cfg.events, "push_robot", None) is None
    assert len(cfg.actions.joint_pos.no_load_speed) == 20
    saved = {"rewards": {"launch": {"params": {"forward": 99.0, "yaw": yaw}}}}
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    with pytest.raises(ValueError, match="jump target"):
        cfg.restore_checkpoint(tmp_path / "model.pt", overrides, for_play=bool(suffix))


@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_push_reuses_cube_and_resets_it_each_episode(suffix):
    from wuji_hand_locolab.assets.objects.cube.cube import REORIENT_CUBE_CFG
    from wuji_hand_locolab.tasks.manager_based.manipulation.reorient.mdp.observations import object_pos_b

    cfg, runner = resolve_task_config(f"Push-Cube-WujiHand2{suffix}", "z_rl_cfg_entry_point", overrides=[])
    assert runner.experiment_name == "wuji_hand2_push_cube"
    assert cfg.scene.object.spawn.usd_path == REORIENT_CUBE_CFG.spawn.usd_path
    assert cfg.events.reset_object.params["asset_cfg"].name == "object"
    assert cfg.observations.policy.cube.func is cfg.observations.critic.cube.func is object_pos_b
    assert cfg.rewards.cube_speed.params["asset_cfg"].name == "object"
    assert cfg.rewards.joint_pos_limits.weight == -30.0
    assert cfg.rewards.action_l2.weight == -0.2
    assert cfg.commands.twist.ranges.lin_vel_x == (0.14, 0.14)
    assert cfg.curriculum is None


@pytest.mark.parametrize(
    "task,override", [("Velocity-Biped", "env.pair=MR"), ("Flip", "env.rewards.flip_rate.params.axis=0")]
)
def test_inconsistent_late_overrides_cannot_change_a_single_selector(task, override):
    with pytest.raises(ValueError, match="presets="):
        cfg, _ = resolve_task_config(f"{task}-WujiHand2", "z_rl_cfg_entry_point", overrides=[override])
        cfg.validate()


def test_course_is_reproducible():
    a = command_course(256, 31415)
    np.testing.assert_array_equal(a, command_course(256, 31415))
    assert a.shape == (4, 256, 3)
    assert ((a >= [-0.18, -0.14, -0.45]) & (a <= [0.24, 0.14, 0.45])).all()
    assert (a == 0).all(axis=2).any()
    assert not np.array_equal(a, command_course(256, 42))


def test_omni_command_curriculum_is_optional():
    for overrides in ([], ["presets=staged"], []):
        cfg, runner = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=overrides)
        cfg.validate()
        assert runner.experiment_name == "wuji_hand2_omni"
        assert runner.max_iterations == 5801
        assert cfg.commands.twist.ranges.lin_vel_x == (-0.18, 0.24)
        assert cfg.commands.twist.rel_standing_envs == 0.15
        assert runner.num_steps_per_env == 24 and runner.algorithm.num_mini_batches == 6
        if not overrides:
            assert "five_finger_support" not in cfg.curriculum
            assert cfg.curriculum["action_l2"].params["weight"] == -0.15
            contact = cfg.rewards.five_finger_support.params
            assert contact["weakest_weight"] == 0.5
            assert cfg.scene.fingertip_contact.force_threshold == contact["min_load"]
            assert cfg.rewards.standing_contact.params["sensor_cfg"].body_names == contact["sensor_cfg"].body_names
        else:
            assert cfg.curriculum.command_vel.params["stages"][0]["lin_vel_x"] == (-0.12, 0.18)


@pytest.mark.parametrize("direction", ["Forward", "Side"])
def test_roll_playback_restores_motor_update_rate(tmp_path, direction):
    from isaaclab.utils.io import dump_yaml

    task = "Flip-WujiHand2-Play"
    cfg, _ = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=[f"presets={direction.lower()}"])
    checkpoint = tmp_path / "model.pt"
    saved = {"decimation": 20, "sim": {"dt": 0.001, "render_interval": 20}}
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.sim.dt == 0.001 and cfg.sim.render_interval == cfg.decimation == 20
    assert cfg.decimation * cfg.sim.dt == pytest.approx(0.02)
    cfg.decimation, cfg.sim.dt = 40, 0.0005
    cfg.restore_checkpoint(checkpoint, ["env.decimation=40", "env.sim.dt=0.0005"], for_play=True)
    assert cfg.decimation == 40 and cfg.sim.dt == 0.0005
    cfg.rewards.flip_orientation = None
    cfg.validate_config()
    wrong_axis = 1 - cfg.rewards.flip_rate.params["axis"]
    saved["rewards"] = {"flip_rate": {"params": {"axis": wrong_axis}}}
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    with pytest.raises(ValueError, match="roll axis"):
        cfg.restore_checkpoint(checkpoint, [], for_play=True)


@pytest.mark.parametrize(
    "task,preset",
    [
        ("Velocity-Omni", None),
        ("Velocity-Biped", "im"),
        ("Push-Cube", None),
        ("Recovery-Side", None),
        ("Flip", "forward"),
        ("Flip", "side"),
        ("Jump", None),
        ("Jump", "long"),
        ("Jump", "turn"),
        ("Balance", None),
        ("Balance", "wave"),
        ("Balance", "sway"),
    ],
)
def test_demo_playback_fields(task, preset):
    """A bundled policy should never silently depend on a future training default."""
    from isaaclab.utils.io import load_yaml

    overrides = [f"presets={preset}"] if preset else []
    env, runner = resolve_task_config(f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=overrides)
    root = Path(__file__).resolve().parents[1] / "logs" / "z_rl" / runner.experiment_name
    (checkpoint,) = root.glob("*_demo/model_*.pt")
    saved = load_yaml(str(checkpoint.parent / "params/env.yaml"))
    env.restore_checkpoint(checkpoint, [], for_play=True)
    resolved = env.to_dict()
    for path in env._playback_fields():
        *parents, field = path.split(".")
        target, settings = resolved, saved
        for name in parents:
            target = target[name]
            settings = settings.get(name, {})
        if field in target:
            assert field in settings, path
            assert target[field] == settings[field], path
    assert env.decimation * env.sim.dt == pytest.approx(0.02)


def test_bundled_walking_demo():
    """The registered experiment must locate the weights, control settings and command sequence together."""
    cfg, runner = resolve_task_config("Velocity-Omni-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    root = Path(__file__).resolve().parents[1] / "logs" / "z_rl" / runner.experiment_name
    run = root / "2026-12-28_demo"
    checkpoint = run / "model_15.pt"
    assert checkpoint.is_file()
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.actions.joint_pos.alpha == pytest.approx(0.41226211)
    assert cfg.actions.joint_pos.stand_alpha == pytest.approx(0.216)
    policy = cfg.observations.policy
    for term in (policy.projected_gravity, policy.base_ang_vel):
        assert term.delay_min_lag == term.delay_max_lag == 1
    dt = cfg.sim.dt * cfg.decimation
    assert dt == pytest.approx(0.02)
    for name in ("course.csv", "desk.csv"):
        assert load_command_course(run / name, 1, dt).shape == (1000, 1, 3)


@pytest.mark.parametrize("task,preset", [("Velocity-Omni", None), ("Flip", "side"), ("Flip", "forward")])
def test_legacy_actions_are_only_restored_for_old_weights(tmp_path, task, preset):
    from isaaclab.utils.io import dump_yaml

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions import StanceJointPositionAction
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions.legacy import LegacyStanceAction

    cfg, runner = resolve_task_config(
        f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[f"presets={preset}"] if preset else []
    )
    root = Path(__file__).resolve().parents[1] / "logs" / "z_rl" / runner.experiment_name
    (old,) = root.glob("*_demo/model_*.pt")
    new = tmp_path / "model_0.pt"
    dump_yaml(str(tmp_path / "params/env.yaml"), cfg.to_dict())
    cfg.restore_checkpoint(old, [], for_play=False)
    assert cfg.actions.joint_pos.class_type is StanceJointPositionAction
    with pytest.raises(ValueError, match="different action maps"):
        cfg.restore_checkpoint([old, new], [], for_play=True)
    cfg.restore_checkpoint(old, [], for_play=True)
    assert cfg.actions.joint_pos.class_type is LegacyStanceAction
    if task == "Flip":
        assert cfg.actions.joint_pos.settle_start_s == pytest.approx(1.7)
    else:
        assert cfg.actions.joint_pos.stand_alpha > 0
    cfg.restore_checkpoint(new, [], for_play=True)
    assert cfg.actions.joint_pos.class_type is StanceJointPositionAction
    assert cfg.actions.joint_pos.use_default_offset
    assert not hasattr(cfg.actions.joint_pos, "stand_alpha")


def test_play_restores_control_settings_without_changing_the_play_scene(tmp_path):
    from isaaclab.utils.io import dump_yaml

    task = "Velocity-Omni-WujiHand2"
    cfg, _ = resolve_task_config(task + "-Play", "z_rl_cfg_entry_point", overrides=[])
    checkpoint = tmp_path / "model.pt"
    stance = dict(cfg.scene.robot.init_state.joint_pos)
    stance[JOINT_NAMES[0]] = 0.27
    saved = {
        "actions": {
            "joint_pos": {
                "alpha": 0.73,
                "clip": {JOINT_NAMES[5]: (-0.5, 0.5)},
                "digit_scale": (1.0, 0.5, 0.8, 1.1, 1.2),
            }
        },
        "observations": {
            "policy": {
                "base_ang_vel": {"delay_min_lag": 1, "delay_max_lag": 1},
                "joint_vel": {"scale": 0.18, "params": {"lowpass_cutoff_hz": 70.0}},
            }
        },
        "scene": {
            "num_envs": 4096,
            "robot": {"init_state": {"joint_pos": stance}, "soft_joint_pos_limit_factor": 0.78},
        },
    }
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    previous = cfg.actions.joint_pos.alpha
    assert cfg.restore_checkpoint(checkpoint, []) is None
    assert cfg.actions.joint_pos.alpha == previous
    overrides = ["env.actions.joint_pos.alpha=0.2", f"env.scene.robot.init_state.joint_pos.{JOINT_NAMES[0]}=0.12"]
    cfg.scene.robot.init_state.joint_pos[JOINT_NAMES[0]] = 0.12
    load_cfg = cfg.restore_checkpoint(checkpoint, overrides, for_play=True)
    assert cfg.scene.robot.init_state.joint_pos[JOINT_NAMES[0]] == 0.12
    assert load_cfg == {"actor": True, "iteration": True}
    assert cfg.actions.joint_pos.alpha == previous
    assert cfg.actions.joint_pos.digit_scale == (1.0, 0.5, 0.8, 1.1, 1.2)
    assert cfg.observations.policy.base_ang_vel.delay_min_lag == cfg.observations.policy.base_ang_vel.delay_max_lag == 1
    assert cfg.scene.num_envs == 1 and not cfg.observations.policy.enable_corruption
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.actions.joint_pos.alpha == 0.73
    assert cfg.scene.robot.soft_joint_pos_limit_factor == 0.78
    assert cfg.actions.joint_pos.clip == {JOINT_NAMES[5]: (-0.5, 0.5)}
    assert cfg.scene.robot.init_state.joint_pos == stance
    assert cfg.observations.policy.joint_vel.scale == 0.18
    assert cfg.observations.policy.joint_vel.params["lowpass_cutoff_hz"] == 70.0


@pytest.mark.parametrize("legacy", [False, True])
def test_cannot_mix_checkpoints_with_different_action_settings(tmp_path, legacy):
    from isaaclab.utils.io import dump_yaml

    cfg, _ = resolve_task_config(
        "Velocity-Omni-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=["env.actions.joint_pos.alpha=0.5"]
    )
    checkpoints = [tmp_path / run / "model.pt" for run in ("first", "second")]
    for checkpoint, alpha in zip(checkpoints, (0.1, 0.2), strict=True):
        action = {"alpha": alpha}
        if legacy:
            action["digit_scale"] = (1.0,) * 5
        dump_yaml(str(checkpoint.parent / "params/env.yaml"), {"actions": {"joint_pos": action}, "decimation": 20})
    before = cfg.to_dict()
    with pytest.raises(ValueError, match="actions.joint_pos.alpha"):
        cfg.restore_checkpoint(checkpoints, [], for_play=True)
    assert cfg.to_dict() == before
    cfg.restore_checkpoint(checkpoints, ["env.actions.joint_pos.alpha=0.5"], for_play=True)
    assert cfg.actions.joint_pos.alpha == 0.5
    assert cfg.decimation == 20
    assert hasattr(cfg.actions.joint_pos, "digit_scale") is legacy


def test_biped_play_restores_the_clock_for_the_matching_pair(tmp_path):
    from isaaclab.utils.io import dump_yaml

    cfg, _ = resolve_task_config("Velocity-Biped-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=["presets=mr"])
    checkpoint = tmp_path / "model.pt"
    assert cfg.restore_checkpoint(checkpoint, [], for_play=True) == {"actor": True, "iteration": True}
    clock = {"params": {"period": 0.28}}
    saved = {
        "pair": "MR",
        "observations": {"policy": {"phase": clock}, "critic": {"phase": clock}},
        "rewards": {"gait": clock, "clearance": clock},
    }
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.observations.policy.phase.params["period"] == cfg.observations.critic.phase.params["period"] == 0.28
    assert cfg.rewards.gait.params["period"] == cfg.rewards.clearance.params["period"] == 0.28
    assert cfg.curriculum is None
    dump_yaml(str(tmp_path / "params/env.yaml"), dict(saved, pair="IM"))
    with pytest.raises(ValueError, match="walking pair"):
        cfg.restore_checkpoint(checkpoint, [], for_play=True)


@pytest.mark.parametrize(
    "task",
    ["Reorient-Cube", "Velocity-Omni", "Velocity-Biped", "Flip", "Recovery-Side", "Jump", "Balance", "Push-Cube"],
)
def test_play_exports_only_the_cube_with_the_reorientation_adapter(task, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import locolab.utils.deployment as native
    from wuji_hand_locolab.utils.deployment import export_reorient_deployment, reorient

    actor, cube = Mock(), Mock()
    monkeypatch.setattr(native, "export_deployment", actor)
    monkeypatch.setattr(reorient, "export_reorient_deployment", cube)
    cfg, _ = resolve_task_config(f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    env = SimpleNamespace(cfg=cfg)
    path = tmp_path / "policy.onnx"
    export_reorient_deployment(env, path, 1.0)
    selected, unused = (cube, actor) if task == "Reorient-Cube" else (actor, cube)
    selected.assert_called_once_with(env, path, 1.0)
    unused.assert_not_called()


@pytest.mark.parametrize("motion", ["dip", "sway", "wave"])
@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_balance_presets(motion, suffix, tmp_path):
    from isaaclab.utils.io import dump_yaml

    overrides = [] if motion == "dip" else [f"presets={motion}"]
    cfg, runner = resolve_task_config(f"Balance-WujiHand2{suffix}", "z_rl_cfg_entry_point", overrides=overrides)
    assert cfg.rewards.tracking.params["motion"] == motion
    assert runner.experiment_name == f"wuji_hand2_{motion}"
    assert cfg.terminations.palm_contact and cfg.terminations.unsupported
    saved = {"rewards": {"tracking": {"params": {"motion": "unknown"}}}}
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    with pytest.raises(ValueError, match="balance motion"):
        cfg.restore_checkpoint(tmp_path / "model.pt", overrides, for_play=bool(suffix))


@pytest.mark.parametrize("task", ["Velocity-Omni", "Velocity-Biped", "Push-Cube"])
def test_velocity_playback_restores_control_timing(tmp_path, task):
    from isaaclab.utils.io import dump_yaml

    cfg, _ = resolve_task_config(f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    dump_yaml(str(tmp_path / "params/env.yaml"), {"decimation": 8, "sim": {"dt": 0.0025, "render_interval": 8}})
    cfg.restore_checkpoint(tmp_path / "model.pt", [], for_play=True)
    assert cfg.sim.dt == 0.0025 and cfg.sim.render_interval == cfg.decimation == 8
