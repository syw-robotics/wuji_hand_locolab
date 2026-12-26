# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve all training and playback presets without starting the simulator."""

from pathlib import Path
from xml.etree import ElementTree

import gymnasium as gym
import numpy as np
import pytest

from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import locolab.tasks  # noqa: F401
from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES as JOINT_NAMES
from wuji_hand_locolab.utils.locomotion.rollout import command_course, load_command_course, registered_tasks


@pytest.mark.parametrize("variant,alpha", [("Forward", 0.25), ("Omni", 0.32)])
@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_walking_action_filter(variant, alpha, suffix):
    task = f"Velocity-{variant}-WujiHand2{suffix}"
    env, runner = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=[])
    assert runner.experiment_name == f"wuji_hand2_{variant.lower()}"
    assert env.actions.joint_pos.alpha == alpha
    assert env.actions.joint_pos.joint_names == JOINT_NAMES
    assert env.rewards.joint_acc.func is loco_mdp.joint_acc_l2
    assert env.rewards.smoothness.func is loco_mdp.action_smoothness_l2
    assert env.rewards.smoothness.weight < 0 and env.rewards.joint_acc.weight < 0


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
    if "-High" in task:
        assert env.pair == task.split("-")[2]
        assert env.rewards.clearance.weight == -95.0
        assert env.rewards.smooth_twist.params["planar_std"] == 0.04


def test_play_resolves_only_its_own_experiment():

    ids = [
        name
        for name in gym.registry
        if name.endswith("-WujiHand2") and name.startswith(("Velocity-", "Flip-", "Recovery-"))
    ]
    assert len(ids) == 19
    assert sorted(ids) == registered_tasks()
    key = "z_rl_cfg_entry_point"
    dirs = {load_cfg_from_registry(task, key).experiment_name for task in ids}
    assert len(dirs) == len(ids)
    for task in ids:
        assert gym.spec(task).kwargs[key] == gym.spec(task + "-Play").kwargs[key]
        for task_id in (task, task + "-Play"):
            entries = gym.spec(task_id).kwargs
            assert entries["env_cfg_entry_point"].startswith("wuji_hand_locolab.tasks.manager_based.locomotion.")
            assert entries[key].startswith("wuji_hand_locolab.tasks.manager_based.locomotion.")
    assert "wuji_hand2_cube_reorient" not in dirs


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
def test_specialist_commands(mode, twist):
    task = f"Velocity-{mode}-WujiHand2"
    for suffix in ("", "-Play"):
        env, agent = resolve_task_config(task + suffix, "z_rl_cfg_entry_point", overrides=[])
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


@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_recovery_reset(suffix):
    task = "Recovery-Side-WujiHand2"
    cfg, _ = resolve_task_config(task + suffix, "z_rl_cfg_entry_point", overrides=[])
    cfg.validate()
    assert cfg.events.reset_base.params["pose_range"]["roll"] == (1.75, 1.95)
    assert cfg.actions.joint_pos.no_load_speed is not None


def test_course_is_reproducible():
    a = command_course(256, 31415)
    np.testing.assert_array_equal(a, command_course(256, 31415))
    assert a.shape == (4, 256, 3)
    assert ((a >= [-0.18, -0.14, -0.45]) & (a <= [0.24, 0.14, 0.45])).all()
    assert (a == 0).all(axis=2).any()
    assert not np.array_equal(a, command_course(256, 42))


def test_omni_uses_full_ranges_without_overwriting_the_flat_curriculum():
    for name, speed, scheduled in (("Omni", 0.24, False), ("Flat", 0.18, True)):
        cfg, _ = resolve_task_config(f"Velocity-{name}-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
        cfg.validate()
        assert cfg.commands.twist.ranges.lin_vel_x[1] == speed
        assert cfg.commands.twist.rel_standing_envs == 0.15
        assert (cfg.curriculum is not None) == scheduled


@pytest.mark.parametrize("direction", ["Forward", "Side"])
def test_roll_playback_restores_motor_update_rate(tmp_path, direction):
    from isaaclab.utils.io import dump_yaml

    task = f"Flip-{direction}-WujiHand2-Play"
    cfg, _ = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=[])
    checkpoint = tmp_path / "model.pt"
    saved = {"decimation": 20, "sim": {"dt": 0.001, "render_interval": 20}}
    dump_yaml(str(tmp_path / "params/env.yaml"), saved)
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.sim.dt == 0.001 and cfg.sim.render_interval == cfg.decimation == 20
    assert cfg.decimation * cfg.sim.dt == pytest.approx(0.02)
    cfg.decimation, cfg.sim.dt = 40, 0.0005
    cfg.restore_checkpoint(checkpoint, ["env.decimation=40", "env.sim.dt=0.0005"], for_play=True)
    assert cfg.decimation == 40 and cfg.sim.dt == 0.0005


def test_bundled_walking_demo():
    """The registered experiment must locate the weights, control settings and command sequence together."""
    cfg, runner = resolve_task_config("Velocity-Omni-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    root = Path(__file__).resolve().parents[1] / "logs" / "z_rl" / runner.experiment_name
    run = root / "2026-12-23_14-11-15_newton_mjwarp"
    checkpoint = run / "model_3700.pt"
    assert checkpoint.is_file()
    cfg.restore_checkpoint(checkpoint, [], for_play=True)
    assert cfg.actions.joint_pos.alpha == pytest.approx(0.4245232)
    assert cfg.actions.joint_pos.stand_alpha == 0
    policy = cfg.observations.policy
    for term in (policy.projected_gravity, policy.base_ang_vel):
        assert term.delay_min_lag == term.delay_max_lag == 1
    dt = cfg.sim.dt * cfg.decimation
    assert dt == pytest.approx(0.02)
    assert load_command_course(run / "course.csv", 1, dt).shape == (1000, 1, 3)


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


def test_cannot_mix_checkpoints_with_different_action_settings(tmp_path):
    from isaaclab.utils.io import dump_yaml

    cfg, _ = resolve_task_config("Velocity-Flat-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    checkpoints = [tmp_path / run / "model.pt" for run in ("first", "second")]
    for checkpoint, alpha in zip(checkpoints, (0.1, 0.2), strict=True):
        dump_yaml(str(checkpoint.parent / "params/env.yaml"), {"actions": {"joint_pos": {"alpha": alpha}}})
    with pytest.raises(ValueError, match="actions.joint_pos.alpha"):
        cfg.restore_checkpoint(checkpoints, [], for_play=True)
    cfg.restore_checkpoint(checkpoints, ["env.actions.joint_pos.alpha=0.5"], for_play=True)
    assert cfg.actions.joint_pos.alpha == 0.5


def test_biped_play_restores_the_clock_for_the_matching_pair(tmp_path):
    from isaaclab.utils.io import dump_yaml

    cfg, _ = resolve_task_config("Velocity-Biped-MR-Curl-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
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
    ["Reorient-Cube", "Velocity-Omni", "Velocity-Biped-MR", "Flip-Forward", "Recovery-Side"],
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
