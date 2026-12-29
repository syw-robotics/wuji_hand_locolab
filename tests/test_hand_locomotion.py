# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Check the free-hand contracts without starting simulation or loading a policy."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.utils.hydra import resolve_task_config

import locolab.tasks  # noqa: F401
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import (
    DIGITS,
)
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import (
    HAND2_JOINT_SDK_NAMES as JOINT_NAMES,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.observations import phase_features
from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import flip_gravity
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg.curriculums_cfg import (
    TWIST_STAGE_STEPS,
    twist_stages,
)
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions import StanceJointPositionAction
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions.legacy import LegacyStanceAction
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.curriculums import command_velocity_stages


@pytest.mark.parametrize(
    "task,preset,axis", [("Velocity-Omni", "staged", None), ("Flip", "forward", 1), ("Flip", "side", 0)]
)
@pytest.mark.parametrize("play", [False, True])
def test_hand_tasks(task, preset, axis, play):
    name = task + "-WujiHand2" + ("-Play" if play else "")
    # Playback always uses the full command range.
    overrides = [f"presets={preset}"]
    cfg, agent = resolve_task_config(name, "z_rl_cfg_entry_point", overrides=overrides)
    cfg.validate()
    assert cfg.scene.num_envs == (1 if play else 4096)
    assert cfg.decimation * cfg.sim.dt == pytest.approx(0.02)
    for sensor in (cfg.scene.fingertip_contact, cfg.scene.palm_contact):
        assert sensor.filter_shape_prim_expr == [f"{cfg.scene.ground.prim_path}/.*"]
    assert cfg.observations.policy.enable_corruption == (not play)
    assert cfg.actions.joint_pos.joint_names == JOINT_NAMES
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    runner = agent.to_dict()
    assert "stochastic" not in runner["actor"] and "stochastic" not in runner["critic"]
    for term in (cfg.observations.policy.projected_gravity, cfg.observations.policy.base_ang_vel):
        assert term.delay_min_lag == term.delay_max_lag == 1
    assert len(cfg.actions.joint_pos.no_load_speed) == 20
    distribution = runner["actor"]["distribution_cfg"]
    action = cfg.actions.joint_pos
    assert action.class_type is StanceJointPositionAction
    assert action.use_default_offset and action.clip is None
    assert action.alpha == 0.5
    assert not {"stand_alpha", "digit_scale", "stand_offset", "settle_start_s"} & vars(action).keys()
    if axis is None:
        assert distribution["init_std"] == pytest.approx(0.28)
        assert cfg.episode_length_s == 20
        assert cfg.terminations.unsupported.params["max_steps"] == 6
        assert cfg.actions.joint_pos.scale == 0.5
        assert agent.algorithm.schedule == "adaptive"
        assert agent.algorithm.desired_kl == 0.025
        assert (cfg.curriculum is None) == play
    else:
        assert agent.experiment_name == ("wuji_hand2_flip" if axis else "wuji_hand2_side_flip")
        assert cfg.episode_length_s == 3
        assert cfg.is_finite_horizon
        assert cfg.actions.joint_pos.scale == 1
        assert distribution["init_std"] == pytest.approx(0.3)
        assert tuple(distribution["std_range"]) == (0.05, 0.35)
        assert agent.algorithm.schedule == "adaptive"
        assert agent.algorithm.desired_kl == 0.02
        assert agent.algorithm.lam == 0.97
        assert cfg.rewards.landing_support.params["min_upright"] == 0.0
        assert agent.algorithm.gamma == 1.0
        assert cfg.curriculum is None
        assert cfg.scene.robot.soft_joint_pos_limit_factor == 0.9
        assert agent.class_name == "OnPolicyRunner"
        assert not getattr(cfg.terminations, "palm_contact", None)
        assert not getattr(cfg.events, "push_robot", None)
        assert cfg.rewards.flip_rate.params["window_s"] == (0.5, 1.5)
        for term in ("flip_orientation", "flip_rate"):
            assert getattr(cfg.rewards, term).params["axis"] == axis


@pytest.mark.parametrize(
    "task,extra",
    [("Velocity-Omni", {"action_l2", "standing_contact"}), ("Push-Cube", {"approach", "cube_speed", "action_l2"})],
)
def test_walking_and_pushing_share_the_legged_objective(task, extra):
    from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import RewardsCfg

    shared = vars(RewardsCfg())
    custom = {name for name, term in shared.items() if getattr(loco_mdp, name, None) is not term.func}
    assert len(shared) == 12 and custom == {"five_finger_support"}
    cfg, _ = resolve_task_config(f"{task}-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    terms = vars(cfg.rewards)
    assert set(terms) == set(shared) | extra | {"solver_fault"}
    assert all(terms[name].func is term.func and terms[name].weight != 0 for name, term in shared.items())
    # Pushing only tightens the joint range.
    changed = {name for name, term in shared.items() if terms[name].weight != term.weight}
    if task == "Push-Cube":
        assert changed == {"joint_pos_limits"}
    else:
        assert "five_finger_support" in changed and terms["joint_pos_limits"].weight == -35.0
        assert terms["standing_contact"].func is loco_mdp.feet_standing_contact


@pytest.mark.parametrize("presets", ["forward,beta", "side,alignment", "forward,beta,alignment"])
def test_roll_distribution_and_curriculum_are_independent(presets):
    for suffix in ("", "-Play"):
        cfg, agent = resolve_task_config(
            f"Flip-WujiHand2{suffix}", "z_rl_cfg_entry_point", overrides=[f"presets={presets}"]
        )
        cfg.validate()
        expected = "BetaDistribution" if "beta" in presets else "GaussianDistribution"
        assert agent.actor.distribution_cfg.class_name == expected
        assert cfg.rewards.flip_rate.params["axis"] == int("forward" in presets)
        if "alignment" in presets and not suffix:
            assert set(cfg.curriculum) == {"flip_orientation", "dof_pos_limits"}
            for name, term in cfg.curriculum.items():
                assert term.params["num_steps"] == 48_000
                assert term.params["weight"] < getattr(cfg.rewards, name).weight < 0
        else:
            assert cfg.curriculum is None


def test_native_velocity_tracker_stays_close_to_the_palm_origin():
    """Rollouts are scored at the palm origin, while LocoLab tracks the mount's center of mass."""
    from xml.etree import ElementTree

    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import FREE_XML

    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    inertial = ElementTree.parse(FREE_XML).find(".//body[@name='r_mount']/inertial")
    offset = math.hypot(*map(float, inertial.get("pos").split()[:2]))
    error = offset * max(map(abs, cfg.commands.twist.ranges.ang_vel_z))
    assert error < 0.1 * cfg.rewards.track_lin_vel_xy_exp.params["std"]


def test_joint_normalization_preserves_bias_order_and_unbiased_critic():
    from isaaclab.envs import mdp
    from isaaclab.managers import SceneEntityCfg

    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    actor, critic = cfg.observations.policy.joint_pos, cfg.observations.critic.joint_pos
    data = SimpleNamespace(
        joint_pos=SimpleNamespace(torch=torch.tensor([[1.1, 0.5, 2.0]])),
        soft_joint_pos_limits=SimpleNamespace(torch=torch.tensor([[[0.0, 1.0], [-1.0, 1.0], [0.0, 4.0]]])),
    )
    robot = SimpleNamespace(data=data, encoder_bias=torch.tensor([[-0.2, -2.0, 0.5]]))
    env = SimpleNamespace(scene={"robot": robot})
    cfg = SceneEntityCfg("robot", joint_ids=[2, 0, 1])
    torch.testing.assert_close(actor.func(env, cfg), torch.tensor([[0.25, 0.8, -1.0]]))
    assert critic.func is mdp.joint_pos_limit_normalized
    torch.testing.assert_close(critic.func(env, cfg).clamp(*critic.clip), torch.tensor([[0.0, 1.0, 0.5]]))


def test_ground_loads_keep_body_order_and_opposing_forces():
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.observations import ground_loads

    forces = torch.tensor([[[[3.0, 4.0, 0.0], [-3.0, -4.0, 0.0]], [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]]])
    torch.testing.assert_close(ground_loads(forces[:, :, :1]), torch.tensor([[5.0, 1.0]]))
    torch.testing.assert_close(ground_loads(forces), torch.tensor([[10.0, 1.0]]))


def test_flip_phase_and_direction():
    time = torch.tensor([0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 3.0])
    features = phase_features(time)
    assert features.shape == (7, 6)
    torch.testing.assert_close(features[0], torch.tensor([0.0] * 3 + [1.0] * 3))
    for axis, quarter in [(1, [1.0, 0.0, 0.0]), (0, [0.0, -1.0, 0.0])]:
        g = flip_gravity(time, 0.5, 1.0, axis)
        torch.testing.assert_close(g[[0, 1, 5, 6]], torch.tensor([[0.0, 0.0, -1.0]]).expand(4, -1))
        torch.testing.assert_close(g[2], torch.tensor(quarter))
        torch.testing.assert_close(g[3], torch.tensor([0.0, 0.0, 1.0]))
        torch.testing.assert_close(g[4], -g[2])


def _action_stub(cls, **attrs):
    """Exercise the action mapping without loading a simulation backend."""
    term = object.__new__(cls)
    vars(term).update(attrs)
    return term


def test_clip_before_stance_ema():
    term = _action_stub(
        StanceJointPositionAction,
        _raw_actions=torch.zeros(1, 2),
        _processed_actions=torch.zeros(1, 2),
        _limits=torch.tensor([[[-0.1, 0.1], [-0.25, 0.25]]]),
        _scale=0.5,
        _offset=torch.tensor([[0.0, 0.4]]),
        cfg=SimpleNamespace(alpha=0.5),
    )
    term.process_actions(torch.tensor([[4.0, -4.0]]))
    torch.testing.assert_close(term._raw_actions, torch.tensor([[1.0, -1.0]]))
    torch.testing.assert_close(term._processed_actions, torch.tensor([[0.05, -0.05]]))


def test_omni_curriculum_resumes_runtime_ranges_before_reset():
    from locolab.utils.curriculum import curriculum_state, restore_curriculum, resume_field_paths

    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=["presets=staged"])
    ranges = cfg.commands.twist.ranges
    resets = []
    env = SimpleNamespace(
        common_step_counter=TWIST_STAGE_STEPS[-1],
        curriculum_manager=SimpleNamespace(active_terms=["command_vel"], cfg=cfg.curriculum),
        command_manager=SimpleNamespace(cfg=cfg.commands, get_term=lambda _: SimpleNamespace(cfg=cfg.commands.twist)),
        event_manager=SimpleNamespace(active_terms={}),
        reset=lambda: resets.append((ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)),
    )
    term = cfg.curriculum.command_vel
    term.func(env, torch.arange(1), **term.params)
    expected = (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
    paths = resume_field_paths(env)
    state = curriculum_state(env, paths)
    env.common_step_counter = 0
    ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
    restore_curriculum(env, paths, state, "torch")
    assert resets == [expected]
    assert env.common_step_counter == TWIST_STAGE_STEPS[-1]


def test_twist_curriculum_uses_control_steps():
    term = SimpleNamespace(cfg=SimpleNamespace(ranges=SimpleNamespace()))
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: term))
    stages = twist_stages(TWIST_STAGE_STEPS)
    for step, speed in [(0, 0.18), (95_999, 0.18), (96_000, 0.2), (255_999, 0.2), (256_000, 0.24)]:
        env.common_step_counter = step
        metrics = command_velocity_stages(env, torch.arange(1), "twist", stages)
        assert metrics["lin_vel_x_max"] == speed


@pytest.mark.parametrize("pair, feet", [("IM", (1, 2)), ("MR", (2, 3))])
@pytest.mark.parametrize("play", [False, True])
def test_biped_uses_native_hand(pair, feet, play):
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import WUJI_HAND2_RIGHT_CFG
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_actuators import HAND2_DRIVE
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_POSITION_SCALE

    task = "Velocity-Biped-WujiHand2" + ("-Play" if play else "")
    env, agent = resolve_task_config(task, "z_rl_cfg_entry_point", overrides=[f"presets={pair.lower()}"])
    env.validate()
    assert env.pair == pair
    assert env.scene.robot.init_state.pos[2] == (0.2052 if pair == "IM" else 0.2007)
    assert env.rewards.clearance.weight == -95.0
    assert env.rewards.smooth_twist.params["planar_std"] == 0.04
    assert env.decimation == env.scene.ground_contact.history_length == 4
    assert env.decimation * env.sim.dt == pytest.approx(0.02)
    assert env.scene.num_envs == (1 if play else 4096)
    assert env.observations.policy.enable_corruption == (not play)
    robot = env.scene.robot
    assert robot.spawn.usd_path != WUJI_HAND2_RIGHT_CFG.spawn.usd_path
    assert "/r_mount" in WUJI_HAND2_RIGHT_CFG.spawn.rigid_props
    assert robot.joint_sdk_names == list(robot.init_state.joint_pos) == JOINT_NAMES
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert agent.experiment_name == f"wuji_hand2_biped_{pair.lower()}"
    assert env.actions.joint_pos.joint_names == JOINT_NAMES
    for name, (kp, kd, effort) in HAND2_DRIVE.items():
        drive = robot.actuators["fingers"]
        assert (kp, kd, effort) == (drive.stiffness[name], drive.damping[name], drive.joint_effort_limit[name])
        assert HAND2_POSITION_SCALE[name] == pytest.approx(0.25 * effort / kp)
    assert env.rewards.clearance.params["tip_indices"] == feet
    expected = [f"r_{DIGITS[f]}_{part}" for f in feet for part in ("distal", "tip_sensor_frame")]
    assert env.rewards.gait.params["sensor_cfg"].body_names == expected
    assert env.observations.critic.load.params["sensor_cfg"].body_names == expected
    assert env.terminations.nonfoot.params["threshold"] == 1.0
    assert len(env.rewards.arms.params["asset_cfg"].joint_names) == 12
    arms = env.rewards.arms.params["asset_cfg"]
    speed = env.rewards.arm_speed.params["asset_cfg"]
    assert arms is not speed and arms.joint_names == speed.joint_names
    assert arms.preserve_order and speed.preserve_order


def test_biped_ground_history_and_mount():
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.biped import (
        check_mount,
        foot_forces,
        nonfoot_ground,
    )

    forces = torch.zeros(2, 4, 6, 1, 3)
    forces[0, 0, 1, 0, 2] = 4.0
    forces[1, 0, 2, 0, 2] = 1.0
    forces[1, 0, 3, 0, 2] = 2.0
    forces[1, 3, 4, 0, 2] = 1.1
    data = SimpleNamespace(
        force_matrix_w=SimpleNamespace(torch=forces[:, 0]), force_matrix_w_history=SimpleNamespace(torch=forces)
    )
    scene = {"robot": SimpleNamespace(is_fixed_base=True), "ground": SimpleNamespace(data=data)}
    env = SimpleNamespace(scene=scene, num_envs=2)
    with pytest.raises(RuntimeError, match="floating Hand2"):
        check_mount(env, None)
    feet = SimpleNamespace(name="ground", body_ids=[0, 1, 2, 3])
    other = SimpleNamespace(name="ground", body_ids=[4, 5])
    assert foot_forces(env, feet).tolist() == [[4, 0], [0, 3]]
    assert nonfoot_ground(env, other, 1.0).tolist() == [False, True]


def test_landing_support_requires_late_upright_ground_contacts():
    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import recovered_support

    tips = torch.zeros(5, 5, 1, 3)
    tips[:, :3, 0, 2] = 0.1
    tips[4, 0, 0, 2] = 0.04
    palm = torch.zeros(5, 2, 1, 3)
    palm[2, 0, 0, 2] = 0.3
    gravity = torch.tensor([[0.0, 0.0, -1.0]]).repeat(5, 1)
    gravity[3, 2] = 1.0
    env = SimpleNamespace(
        episode_length_buf=torch.tensor([50, 105, 105, 105, 105]),
        step_dt=0.02,
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=gravity))),
            "fingertip_contact": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=tips))),
            "palm_contact": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=palm))),
        },
    )
    torch.testing.assert_close(recovered_support(env, after_s=1.8), torch.tensor([0.0, 0.75, 0.0, 0.0, 0.5]))


def test_biped_clearance_tracks_loaded_marker_and_smooth_swing():
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.biped import step_height

    xyz = torch.zeros(5, 5, 3)
    xyz[..., 2] = 0.004
    xyz[:, 1, 2] += 0.012 * torch.tensor([0.0, 0.5625, 1.0, 0.5625, 0.0])

    # During the second half of the period only the first finger should swing.
    class Scene(dict):
        env_origins = torch.zeros(5, 3)

    scene = Scene(sites=SimpleNamespace(data=SimpleNamespace(target_pos_w=SimpleNamespace(torch=xyz))))
    env = SimpleNamespace(
        scene=scene,
        episode_length_buf=torch.arange(4, 9),
        step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda _: torch.ones(5, 3)),
    )
    error = step_height(env, (1, 2), 0.16, 0.016, 0.5, "twist", stance_height=0.004, smooth=True)
    torch.testing.assert_close(error, torch.zeros_like(error))


@pytest.mark.parametrize("pair", ["im", "mr"])
@pytest.mark.parametrize("suffix", ["", "-Play"])
def test_curl_only_limits_the_three_free_digits(pair, suffix):
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_POSITION_SCALE
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.mdp_cfg import pair_selectors

    name = f"Velocity-Biped-WujiHand2{suffix}"
    curl, _ = resolve_task_config(name, "z_rl_cfg_entry_point", overrides=[f"presets={pair}"])
    idle = pair_selectors(curl.pair)[-1].joint_names
    assert len(idle) == 12
    for name, scale in HAND2_POSITION_SCALE.items():
        assert curl.actions.joint_pos.scale[name] == pytest.approx(scale * (0.04 if name in idle else 1.0))
    # configclass runs post-init again when copying or replacing a field.
    expected = curl.actions.joint_pos.scale.copy()
    assert curl.copy().actions.joint_pos.scale == expected
    assert curl.replace(seed=7).actions.joint_pos.scale == expected
    assert curl.actions.joint_pos.scale == expected
    assert curl.rewards.twist_error.weight < 0
    assert curl.rewards.arm_speed.weight == -0.08
    assert curl.rewards.arms.weight == -3.0


def test_curl_curriculum_keeps_support_drives_and_deploys_final_scale():
    from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_POSITION_SCALE
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.curriculums import reduce_free_motion

    task = "Velocity-Biped-WujiHand2"
    train, _ = resolve_task_config(
        task, "z_rl_cfg_entry_point", overrides=["env.curriculum.free_motion.params.steps=100"]
    )
    play, _ = resolve_task_config(task + "-Play", "z_rl_cfg_entry_point", overrides=[])
    assert play.curriculum is None
    action = SimpleNamespace(cfg=train.actions.joint_pos, _scale=torch.zeros(2, 20))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: action))
    initial = torch.tensor(list(HAND2_POSITION_SCALE.values()))
    final = torch.tensor(list(play.actions.joint_pos.scale.values()))
    for step in (0, 40, 40, 100, 120):
        env.common_step_counter = step
        reduce_free_motion(env, torch.tensor([0]), **train.curriculum.free_motion.params)
        expected = torch.lerp(initial, final, min(1.0, step / 100))
        torch.testing.assert_close(action._scale, expected.expand(2, -1))
        torch.testing.assert_close(action._scale[0, 4:12], initial[4:12])


@pytest.mark.parametrize("pair", ["IM", "MR"])
def test_curl_resumes_at_the_saved_step_before_the_first_action(pair):
    from locolab.utils.curriculum import curriculum_state, restore_curriculum, resume_field_paths

    task = "Velocity-Biped-WujiHand2"
    cfg, _ = resolve_task_config(
        task,
        "z_rl_cfg_entry_point",
        overrides=[f"presets={pair.lower()}", "env.curriculum.free_motion.params.steps=100"],
    )
    term = cfg.curriculum.free_motion
    action = SimpleNamespace(cfg=cfg.actions.joint_pos, _scale=torch.zeros(2, 20))
    env = SimpleNamespace(
        common_step_counter=40,
        curriculum_manager=SimpleNamespace(active_terms=["free_motion"], cfg=cfg.curriculum),
        event_manager=SimpleNamespace(active_terms={}),
        action_manager=SimpleNamespace(get_term=lambda name: action),
        reset=lambda: term.func(env, torch.arange(2), **term.params),
    )
    assert env.reset() == 0.4
    expected = action._scale.clone()
    paths = resume_field_paths(env)
    state = curriculum_state(env, paths)
    env.common_step_counter = 0
    term.params["steps"] = 0
    action._scale.zero_()
    restore_curriculum(env, paths, state, "torch")
    assert env.common_step_counter == 40 and term.params["steps"] == 100
    torch.testing.assert_close(action._scale, expected)
    term.resume = False
    assert not resume_field_paths(env)


def test_legacy_settling_after_a_roll_is_per_environment():
    term = _action_stub(
        LegacyStanceAction,
        _env=SimpleNamespace(episode_length_buf=torch.tensor([1, 3, 6]), step_dt=0.5),
        _raw_actions=torch.zeros(3, 2),
        _processed_actions=torch.zeros(3, 2),
        _limits=torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]]),
        _scale=0.5,
        _offset=torch.tensor([[0.0, 0.4]]),
        cfg=SimpleNamespace(alpha=1.0, stand_alpha=0.0, settle_start_s=1.0, settle_duration_s=1.0, settle_residual=0.0),
    )
    term.process_actions(torch.ones(3, 2))
    torch.testing.assert_close(term._processed_actions, torch.tensor([[0.5, 0.9], [0.25, 0.65], [0.0, 0.4]]))
    torch.testing.assert_close(term._raw_actions, torch.ones(3, 2))


@pytest.mark.parametrize("task,preset", [("Velocity-Omni", None), ("Flip", "forward"), ("Flip", "side")])
def test_policy_retains_control_at_rest_and_after_landing(task, preset):
    cfg, _ = resolve_task_config(
        f"{task}-WujiHand2", "z_rl_cfg_entry_point", overrides=[f"presets={preset}"] if preset else []
    )
    action = cfg.actions.joint_pos
    term = _action_stub(
        action.class_type,
        _env=SimpleNamespace(
            episode_length_buf=torch.tensor([1, 90, 149]),
            step_dt=0.02,
            command_manager=SimpleNamespace(get_command=lambda _: torch.zeros(3, 3)),
        ),
        _raw_actions=torch.zeros(3, 20),
        _processed_actions=torch.zeros(3, 20),
        _limits=torch.tensor([-1.0, 1.0]).expand(3, 20, 2),
        _scale=action.scale,
        _offset=torch.zeros(3, 20),
        cfg=action,
    )
    for value in (0.25, -0.25):
        term._processed_actions.zero_()
        outputs = torch.full((3, 20), value)
        term.process_actions(outputs)
        torch.testing.assert_close(term._processed_actions, outputs * action.scale * action.alpha)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_legacy_stop_does_not_override_yaw_or_walking(sign):
    twist = sign * torch.tensor([[0.0, 0.0, 0.42], [0.0, 1.0e-5, 0.0], [1.01e-5, 0.0, 0.0]])
    term = _action_stub(
        LegacyStanceAction,
        _env=SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: twist)),
        _raw_actions=torch.zeros(3, 2),
        _processed_actions=torch.zeros(3, 2),
        _limits=torch.tensor([[[-0.2, 0.2], [-0.25, 0.25]]]),
        _scale=0.5,
        _offset=torch.tensor([[0.05, -0.3]]),
        _stand_offset=torch.tensor([-0.1, 0.6]),
        cfg=SimpleNamespace(alpha=0.5, stand_alpha=0.2, settle_start_s=-1.0),
    )
    term.process_actions(torch.ones(3, 2))
    torch.testing.assert_close(term._processed_actions, torch.tensor([[0.10, 0.10], [-0.01, 0.05], [0.10, 0.10]]))
    torch.testing.assert_close(term._raw_actions, torch.ones(3, 2))


def test_roll_presets_share_the_objective_and_policy_interface():
    from isaaclab.envs.mdp import action_l2

    from locolab.tasks.manager_based.locomotion.velocity import mdp as loco_mdp

    forward, agent = resolve_task_config("Flip-WujiHand2", "z_rl_cfg_entry_point", overrides=["presets=forward"])
    side, side_agent = resolve_task_config("Flip-WujiHand2", "z_rl_cfg_entry_point", overrides=["presets=side"])
    for name in ("flip_rate", "flip_orientation"):
        assert getattr(forward.rewards, name).params["axis"] == 1
        assert getattr(side.rewards, name).params["axis"] == 0
        getattr(side.rewards, name).params["axis"] = 1
    assert forward.rewards.to_dict() == side.rewards.to_dict()
    assert forward.actions.to_dict() == side.actions.to_dict()
    assert agent.algorithm.to_dict() == side_agent.algorithm.to_dict()
    assert agent.actor.to_dict() == side_agent.actor.to_dict()
    assert forward.rewards.action_l2.func is action_l2
    assert forward.rewards.dof_pos_limits.func is loco_mdp.joint_pos_limits
    for name in ("joint_vel_l2", "joint_torques_l2", "action_rate_l2"):
        assert getattr(forward.rewards, name).func is getattr(loco_mdp, name)


@pytest.mark.parametrize("axis", [0, 1])
def test_roll_progress_requires_net_rotation_and_resets_per_episode(axis):
    from isaaclab.managers import RewardTermCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import RollProgress, flip_gravity

    time = torch.zeros(6)
    gravity = SimpleNamespace(torch=None)
    orientation = SimpleNamespace(torch=torch.zeros(len(time), 4))
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        episode_length_buf=time,
        num_envs=len(time),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity, root_quat_w=orientation))},
    )
    term = RollProgress(RewardTermCfg(func=RollProgress, weight=1.0, params={"axis": axis}), env)
    total = torch.zeros_like(time)
    # Full turn, out and back across the branch cut, reverse, two turns, invalid projection, no turn.
    for i in range(151):
        time.fill_(i)
        u = min(max((i - 25) / 50, 0.0), 1.0)
        turns = torch.tensor([u, 1.5 * min(u, 1.0 - u), -u, 2 * u, u, 0.0])
        angle = turns * (2.0 * math.pi)
        g = flip_gravity(torch.zeros_like(time), 0, 1, axis)
        g[:, 1 - axis] = (2 * axis - 1) * angle.sin()
        g[:, 2] = -angle.cos()
        if i == 40:
            g[4] = 0.0
            g[4, axis] = 1.0
        gravity.torch = g
        orientation.torch[:, axis] = (0.5 * angle).sin()
        orientation.torch[:, 3] = (0.5 * angle).cos()
        if i % 2:
            orientation.torch.neg_()
        total += term(env, (0.5, 1.5), axis) * env.step_dt
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(total / (2.0 * math.pi), expected, atol=2e-6, rtol=0.0)
    term.reset(torch.tensor([0, 4]))
    assert not term.invalid.any()
    assert term.credit[0] == 0.0
    for i in range(151):
        time[[0, 4]] = i
        rate = term(env, (0.5, 1.5), axis)
        assert not rate[[0, 4]].any()
    for state in (term.angle, term.body_angle):
        assert not state[[0, 4]].any()
        assert state[3].item() == pytest.approx(4 * math.pi)
    term.reset()
    assert not term.credit.any() and not term.angle.any() and not term.body_angle.any()


def test_roll_progress_rejects_yaw_that_looks_like_a_full_turn():
    axis = 0
    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils.math import quat_from_euler_xyz

    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import RollProgress

    time = torch.zeros(1)
    gravity = SimpleNamespace(torch=None)
    orientation = SimpleNamespace(torch=None)
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        episode_length_buf=time,
        num_envs=1,
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity, root_quat_w=orientation))},
    )
    term = RollProgress(RewardTermCfg(func=RollProgress, weight=1.0, params={"axis": axis}), env)
    # At 30 degrees pitch a full yaw subtracts half a turn from body X, without changing the gravity trace.
    pitch = torch.full_like(time, math.pi / 6.0)
    env.step_dt = 0.01
    for i in range(101):
        time.fill_(50 + i)
        roll = (time - 50) * (2.0 * math.pi / 100.0)
        gravity.torch = torch.stack((pitch.sin(), -pitch.cos() * roll.sin(), -pitch.cos() * roll.cos()), dim=1)
        orientation.torch = quat_from_euler_xyz(roll, pitch, roll)
        term(env, (0.5, 1.5), 0)
    assert term.angle.item() == pytest.approx(2.0 * math.pi, abs=1e-5)
    assert term.credit.item() == pytest.approx(math.pi, abs=0.002)


def test_ground_support_ignores_single_frame_contact_and_resets_per_environment():
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import FiveFingerSupport

    force = torch.ones(3, 5, 1, 3)
    command = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.0], [0.12, 0.0, 0.0]])
    tips = SceneEntityCfg("tips", body_names=list("TIMRL"))
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        num_envs=3,
        scene={"tips": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=force)))},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    reward = FiveFingerSupport(RewardTermCfg(func=FiveFingerSupport, weight=1.0, params={"sensor_cfg": tips}), env)

    for invalid in (-0.01, 1.5, float("nan"), float("inf")):
        cfg = RewardTermCfg(func=FiveFingerSupport, weight=1.0, params={"sensor_cfg": tips, "weakest_weight": invalid})
        with pytest.raises(ValueError, match="weakest_weight"):
            FiveFingerSupport(cfg, env)

    def measure(weight=0.0):
        return reward(env, tips, "twist", min_load=0.2, target_duty=0.35, time_constant=0.3, weakest_weight=weight)

    force[0, 2] = 0.0
    for step in range(30):
        # A hard strike in a single frame cannot replace regular support.
        force[2, 2] = 500.0 * (step % 2)
        result = measure()
    torch.testing.assert_close(result, torch.tensor([0.8, 1.0, 0.8]))
    force[2, 2] = 0.0
    torch.testing.assert_close(measure(0.12), torch.tensor([0.704, 1.0, 0.704]))
    torch.testing.assert_close(measure(1.0), torch.tensor([0.0, 1.0, 0.0]))
    # Stopping discards the walking history and then needs all five digits at once.
    command[0] = torch.tensor([-1.0e-5, 1.0e-5, 0.0])
    force[0, 2] = 1.0
    assert measure()[0] == 0.0 and measure()[0] == 1.0
    command[0, 2] = -1.01e-5
    force[1, 4] = 0.0
    assert measure()[1] == 0.0
    assert reward.moving[0].item()
    reward.reset(torch.tensor([0]))
    assert not reward.duty[0].any() and reward.duty[2, 0] > 0.35
    assert measure()[0] == 0.0


def test_solver_fault_discards_only_the_affected_world_reward():
    import warp as wp

    from isaaclab.managers import RewardManager, RewardTermCfg

    from isaaclab_newton.envs.mdp import solver_fault, zero_reward_on_solver_fault

    velocity = torch.tensor([0.5, torch.nan])
    faults = wp.from_torch(~velocity.isfinite())
    backend = SimpleNamespace(get_non_finite_worlds=lambda: faults)
    sim = SimpleNamespace(is_playing=lambda: True, backend_manager=backend)
    env = SimpleNamespace(sim=sim, device="cpu", num_envs=2)
    env.reward_manager = RewardManager(
        {
            "speed": RewardTermCfg(func=lambda env: velocity, weight=2.0),
            "solver_fault": RewardTermCfg(func=zero_reward_on_solver_fault, weight=1.0),
        },
        env,
    )
    assert solver_fault(env).tolist() == [False, True]
    torch.testing.assert_close(env.reward_manager.compute(0.02), torch.tensor([0.02, 0.0]))


def test_flight_requires_low_total_load_across_all_links(monkeypatch):
    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp import jump

    force = torch.zeros(3, 22, 1, 3)
    force[1, 0, 0, 2] = 0.3
    force[2, :, 0, 2] = 0.01  # Each link is below the threshold but the total is not.
    contact = SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=force)))
    env = SimpleNamespace(scene={"ground_contact": contact})
    env.step_dt, env.episode_length_buf = 0.02, torch.full((3,), 35)
    monkeypatch.setattr(jump, "base_pos_z", lambda *_: torch.full((3, 1), 0.20))
    monkeypatch.setattr(jump, "fingertip_clearance", lambda _: torch.full((3, 5), 0.02))
    reward = jump.flight(env, 0.132)
    assert reward[0] > 0 and torch.equal(reward[1:], torch.zeros(2))
    assert torch.all(jump.flight(env, 0.132, require_flight=False) > 0)


def test_launch_projects_velocity_into_horizontal_heading():
    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp import jump

    # Pitching the mount cannot turn vertical speed into forward progress.
    angle = math.pi / 12
    data = SimpleNamespace(
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0, math.sin(angle), 0, math.cos(angle)]])),
        root_link_lin_vel_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 1.4]])),
        root_link_ang_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    env.step_dt, env.episode_length_buf = 0.02, torch.tensor([27, 28, 41, 42])
    reward = jump.launch(env, forward=0.7, yaw=0.0, progress=0.0)
    torch.testing.assert_close(reward, torch.tensor([1.4, 1.4 - 0.7**2, -(0.7**2), 0.0]))

    # The initial training runs used the tilted body frame, which reports backward motion here.
    data.root_link_lin_vel_b = SimpleNamespace(torch=torch.tensor([[-0.7, 0.0, 1.4 * math.cos(2 * angle)]]))
    body = jump.launch(env, forward=0.7, yaw=0.0, progress=0.0, heading_only=False)
    torch.testing.assert_close(body, torch.tensor([1.4 - 0.7**2, 1.4 - 1.4**2, -(1.4**2), -(0.7**2)]))


def test_forward_speed_cannot_gain_from_returning_to_origin():
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import forward_speed

    velocity = torch.zeros(5, 3)
    velocity[:, 0] = torch.tensor([0.1, 0.1, 0.1, 0.1, -0.4])
    cube = SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity)))
    env = SimpleNamespace(scene={"object": cube})
    assert forward_speed(env, SimpleNamespace(name="object"), 0.1).sum().item() == pytest.approx(0.0)


@pytest.mark.parametrize("axis", [0, 1])
def test_roll_first_step_counts_from_each_reset_pose(axis):
    """Isaac Lab computes the first reward after the first physics step."""
    from isaaclab.managers import RewardTermCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import RollProgress

    time = torch.zeros(2)
    g = torch.zeros(2, 3)
    q = torch.zeros(2, 4)
    data = SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=g), root_quat_w=SimpleNamespace(torch=q))
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        episode_length_buf=time,
        num_envs=2,
        scene={"robot": SimpleNamespace(data=data)},
    )
    term = RollProgress(RewardTermCfg(func=RollProgress, weight=1.0, params={"axis": axis}), env)
    initial = torch.tensor([0.16, -0.1])

    def pose(angle):
        g[:, 1 - axis] = (2 * axis - 1) * angle.sin()
        g[:, 2] = -angle.cos()
        q[:, axis] = (0.5 * angle).sin()
        q[:, 3] = (0.5 * angle).cos()

    pose(initial)
    term.reset()
    for i in range(1, 76):
        time.fill_(i)
        u = max(0, (i - 25) / 50)
        # The first hand winds back and only returns to its original orientation.
        pose(initial + math.tau * torch.tensor([0.25 * (u - min(i / 25, 1)), u]))
        term(env, (0.5, 1.5), axis)
    torch.testing.assert_close(term.credit, torch.tensor([0.0, math.tau]), atol=5e-6, rtol=0)
    pose(initial + torch.tensor([0.3, math.tau]))
    term.reset(torch.tensor([True, False]))
    time[0] = 1
    term(env, (0.5, 1.5), axis)
    torch.testing.assert_close(term.credit, torch.tensor([0.0, math.tau]), atol=5e-6, rtol=0)


@pytest.mark.parametrize("axis", [0, 1])
def test_roll_credit_cannot_be_banked_before_start_or_added_after_landing(axis):
    from isaaclab.managers import RewardTermCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import RollProgress

    time = torch.zeros(5)
    gravity = SimpleNamespace(torch=torch.zeros(5, 3))
    quat = SimpleNamespace(torch=torch.zeros(5, 4))
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        num_envs=5,
        episode_length_buf=time,
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity, root_quat_w=quat))},
    )
    term = RollProgress(RewardTermCfg(func=RollProgress, weight=1.0, params={"axis": axis}), env)
    total = torch.zeros_like(time)
    for i in range(151):
        time.fill_(i)
        u = min(max((i - 25) / 50, 0), 1)
        # The last hand winds back a quarter turn before the window and only returns to its initial pose.
        windup = 0.25 * (u - min(i / 25, 1))
        angle = torch.tensor([min(i / 25, 1), max(0, (i - 90) / 60), u, u, windup]) * (2 * math.pi)
        angle[3] -= 0.12 * (u - max(0, (i - 147) / 3))
        gravity.torch[:, 1 - axis] = (2 * axis - 1) * angle.sin()
        gravity.torch[:, 2] = -angle.cos()
        quat.torch[:, axis] = (angle / 2).sin()
        quat.torch[:, 3] = (angle / 2).cos()
        rate = term(env, (0.5, 1.5), axis)
        if i > 90:
            assert (rate <= 0).all()
        assert (term.credit <= 2 * math.pi * u + 2e-6).all()
        total += rate * env.step_dt
    torch.testing.assert_close(total[:2], torch.zeros(2))
    assert total[4].abs().item() < 1e-5
    assert total[2] > total[3] > 0
    assert term.credit[3].item() == pytest.approx(2 * math.pi - 0.12)


@pytest.mark.parametrize("task,extras", [("Push-Cube", 1), ("Reorient-Cube", 2)])
def test_viewer_attaches_one_live_cube_and_only_the_requested_goal(task, extras):
    import mujoco

    from locolab.utils.viewer.assets import robot_mjcf_path

    cfg, _ = resolve_task_config(f"{task}-WujiHand2-Play", "z_rl_cfg_entry_point", overrides=[])
    pose = torch.arange(21, dtype=torch.float32).view(3, 7)
    obj = SimpleNamespace(cfg=cfg.scene.object, data=SimpleNamespace(root_pose_w=SimpleNamespace(torch=pose)))
    command = SimpleNamespace(
        object=obj,
        cfg=SimpleNamespace(marker_pos_offset=(0, 0, 0.1)),
        pos_command_w=torch.zeros(3, 3),
        quat_command_w=pose[:, 3:],
    )
    env = SimpleNamespace(scene={"object": obj}, command_manager=SimpleNamespace(get_term=lambda name: command))
    spec = mujoco.MjSpec.from_file(str(robot_mjcf_path(cfg.scene.robot)))
    extra = cfg.extend_viewer_mjcf(env, spec)
    assert (spec.compile().jnt_type == mujoco.mjtJoint.mjJNT_FREE).sum() == 1 + extras
    pose[2, 0] = 99
    values = extra([2, 0])
    assert values.shape == (2, extras, 7)
    torch.testing.assert_close(values[:, 0], pose[[2, 0]])
    if extras == 2:
        torch.testing.assert_close(values[:, 1, 2], torch.full((2,), 0.1))


def test_reorient_push_curriculum_restores_speed_and_level():
    from locolab.utils.curriculum import curriculum_state, restore_curriculum, resume_field_paths

    cfg, _ = resolve_task_config("Reorient-Cube-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    term = cfg.curriculum.push_speed_levels
    event = cfg.events.push_object_by_setting_speed
    env = SimpleNamespace(
        common_step_counter=384_000,
        num_envs=2,
        episode_length_buf=torch.full((2,), 2000),
        termination_manager=SimpleNamespace(terminated=torch.zeros(2, dtype=torch.bool)),
        curriculum_manager=SimpleNamespace(active_terms=["push_speed_levels"], cfg=cfg.curriculum),
        event_manager=SimpleNamespace(
            active_terms={}, cfg=cfg.events, get_term_cfg=lambda name: getattr(cfg.events, name)
        ),
        reset=lambda: None,
    )
    first = term.func(env, torch.arange(2), **term.params)
    paths = resume_field_paths(env)
    state = curriculum_state(env, paths)
    term.params["level"] = 0.05
    event.params["speed_range"] = (0.0, 0.0)
    env.common_step_counter = 0
    restore_curriculum(env, paths, state, "torch")
    assert event.params["speed_range"][1] == first["top_speed"] > 0
    second = term.func(env, torch.arange(2), **term.params)
    assert second["level"] == pytest.approx(first["level"] + 0.1)
