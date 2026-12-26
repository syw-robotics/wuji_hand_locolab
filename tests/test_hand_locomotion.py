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
    assert runner["actor"]["distribution_cfg"]["init_std"] == pytest.approx(math.exp(-1.5))
    if axis is None:
        assert cfg.episode_length_s == 20
        assert cfg.terminations.unsupported.params["max_steps"] == 6
        assert cfg.actions.joint_pos.no_load_speed is None
        assert cfg.actions.joint_pos.alpha == 0.32 and cfg.actions.joint_pos.scale == 0.5
        assert (cfg.curriculum is None) == play
    else:
        assert agent.experiment_name == ("wuji_hand2_flip" if axis else "wuji_hand2_side_flip")
        assert cfg.episode_length_s == 3
        assert cfg.actions.joint_pos.alpha == 0.8 and cfg.actions.joint_pos.scale == 1
        assert len(cfg.actions.joint_pos.no_load_speed) == 20
        assert agent.class_name == "OnPolicyRunner"
        assert not getattr(cfg.terminations, "palm_contact", None)
        assert not getattr(cfg.events, "push_robot", None)
        assert cfg.rewards.flip_rate.params["window_s"] == (0.5, 1.5)
        for term in ("flip_orientation", "flip_rate", "cross_rate_l2", "axis_gravity"):
            assert getattr(cfg.rewards, term).params["axis"] == axis


def test_palm_tracking_distinguishes_link_from_center_of_mass():
    from isaaclab.envs import mdp

    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    command = torch.tensor([[0.15, 0.0, 0.4]])
    data = SimpleNamespace(
        root_link_lin_vel_b=SimpleNamespace(torch=command),
        root_lin_vel_b=SimpleNamespace(torch=torch.zeros_like(command)),
        root_ang_vel_b=SimpleNamespace(torch=command),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)}, command_manager=SimpleNamespace(get_command=lambda _: command)
    )
    planar = cfg.rewards.track_planar_velocity
    yaw = cfg.rewards.track_yaw_rate
    torch.testing.assert_close(planar.func(env, **planar.params), torch.ones(1))
    assert mdp.track_lin_vel_xy_exp(env, **planar.params).item() < 0.1
    torch.testing.assert_close(yaw.func(env, **yaw.params), mdp.track_ang_vel_z_exp(env, **yaw.params))
    torch.testing.assert_close(yaw.func(env, **yaw.params), torch.ones(1))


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


def test_clip_before_stance_ema():
    term = SimpleNamespace(
        _raw_actions=torch.zeros(1, 2),
        _processed_actions=torch.zeros(1, 2),
        _limits=torch.tensor([[[-0.1, 0.1], [-0.25, 0.25]]]),
        _scale=0.5,
        _offset=torch.tensor([[0.0, 0.4]]),
        cfg=SimpleNamespace(alpha=0.5, stand_alpha=0.0, settle_start_s=-1.0),
    )
    StanceJointPositionAction.process_actions(term, torch.tensor([[4.0, -4.0]]))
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


def test_roll_over_palm_rewards_inversion_only_during_roll():
    from wuji_hand_locolab.tasks.manager_based.locomotion.agility.mdp.rewards import roll_over_palm

    palm = torch.zeros(5, 2, 1, 3)
    palm[:4, 0, 0, 2] = 0.3
    gravity = torch.tensor([[0.0, 0.0, 1.0]]).repeat(5, 1)
    gravity[3, 2] = -1.0
    env = SimpleNamespace(
        episode_length_buf=torch.tensor([35, 50, 65, 50, 50]),
        step_dt=0.02,
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=gravity))),
            "palm_contact": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=palm))),
        },
    )
    torch.testing.assert_close(roll_over_palm(env, (0.8, 1.2)), torch.tensor([0.0, 1.0, 0.0, 0.0, 0.75]))


def test_ground_tracking_wraps_yaw_and_ignores_resets():
    from isaaclab.managers import RewardTermCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import GroundTwistTracking

    xy = torch.zeros(2, 3)
    heading = torch.zeros(2)
    robot = SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=xy), heading_w=SimpleNamespace(torch=heading))
    velocity = torch.tensor([[0.1, 0.0, 0.2], [0.0, 0.1, 0.0]])
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot)},
        device="cpu",
        num_envs=2,
        step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda _: velocity),
    )
    reward = GroundTwistTracking(RewardTermCfg(func=GroundTwistTracking, weight=1.0), env)

    def measure(yaw):
        heading[0] = yaw
        return reward(env, "twist", 0.03, 0.06, 0.5)

    target = torch.full((2,), 2.0)
    torch.testing.assert_close(measure(math.pi - 0.002), target)
    xy[0, 0] -= 0.002
    xy[1, 1] += 0.002
    torch.testing.assert_close(measure(-math.pi + 0.002), target)
    xy[:, :2] += 0.1
    assert (measure(0.0) < 1.5).all()
    xy[1, 0] = torch.nan
    measure(0.0)
    reward.reset(torch.tensor([1]))
    xy[1, 0] = -5.0
    result = measure(0.0)
    assert result[0] < 1.5 and result[1] == 2.0


def test_fingertip_steps_distinguish_dragging_taps_and_swings():
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import FingertipSteps

    xyz = torch.zeros(2, 1, 3)
    force = torch.zeros(2, 1, 1, 3)
    scene = {
        "sites": SimpleNamespace(data=SimpleNamespace(target_pos_w=SimpleNamespace(torch=xyz))),
        "tips": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=force))),
    }
    env = SimpleNamespace(scene=scene, device="cpu", num_envs=2, step_dt=0.02)
    tips = SceneEntityCfg("tips", body_names=["index"])
    reward = FingertipSteps(RewardTermCfg(func=FingertipSteps, weight=-1.0, params={"sensor_cfg": tips}), env)

    def measure(load, height):
        force[..., 2] = load
        xyz[..., 2] = height
        return reward(env, tips, 0.08, 0.005, 0.1)

    xyz[..., 0] = 2
    assert not measure(0, 0.01).any()
    assert not measure(1, 0).any()
    assert not measure(0.08, 0).any()
    assert not measure(0, 0.002).any()
    reward.reset(torch.tensor([1]))
    torch.testing.assert_close(measure(1, 0), torch.tensor([0.75, 0.0]))
    for _ in range(4):
        xyz[..., 0] += 0.005
        assert not measure(0, 0.006).any()
    assert not measure(1, 0).any()
    xyz[..., 0] += 0.002
    assert (measure(1, 0) > 0.9).all()
    measure(1, torch.nan)
    reward.reset()
    assert not measure(1, 0).any()


def test_joint_jerk_sample_rate_and_partial_reset():
    from isaaclab.managers import RewardTermCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import JointJerk

    q = torch.zeros(2, 20)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q)))
    env = SimpleNamespace(scene={"robot": robot}, device="cpu", num_envs=2, step_dt=0.02)
    reward = JointJerk(RewardTermCfg(func=JointJerk, weight=-1.0), env)
    for i in range(4):
        q.fill_(0.01 * i**2)
        assert reward(env, 3000.0).max() < 1.0e-8
    reward.reset(torch.tensor([1]))
    q.fill_(0.16 + 3000 * env.step_dt**3)
    torch.testing.assert_close(reward(env, 3000.0), torch.tensor([1.0, 0.0]))
    q[1] = torch.nan
    reward(env, 3000.0)
    reward.reset(torch.tensor([1]))
    q[1].zero_()
    assert torch.isfinite(reward(env, 3000.0)).all()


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


def test_omni_finger_participation():
    cfg, agent = resolve_task_config(
        "Velocity-Omni-WujiHand2",
        "z_rl_cfg_entry_point",
        overrides=["env.rewards.participation.weight=2.0", "env.rewards.twist_error.weight=-0.65"],
    )
    assert agent.experiment_name == "wuji_hand2_omni"
    assert cfg.rewards.participation.weight == 2.0
    assert cfg.rewards.twist_error.weight == -0.65
    forces = torch.zeros(2, 5, 1, 3)
    env = SimpleNamespace(
        scene={
            "fingertip_contact": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=forces)))
        },
        device="cpu",
        num_envs=2,
        step_dt=0.02,
    )
    term = cfg.rewards.participation
    measure = term.func(term, env)
    for step in range(50):
        forces[..., 2] = 1.0 if step % 10 < 5 else 0.0
        forces[1, 2, 0, 2] = step % 2
        scores = measure(env, **term.params)
    assert scores[0] > 1.8 and scores[1] <= 0.81
    measure.reset(torch.tensor([0]))
    scores = measure(env, **term.params)
    assert scores[0] == 0.0 and scores[1] > 0.6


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


def test_settling_after_a_roll_is_per_environment_and_preserves_the_drives():
    term = SimpleNamespace(
        _env=SimpleNamespace(episode_length_buf=torch.tensor([1, 3, 6]), step_dt=0.5),
        _raw_actions=torch.zeros(3, 2),
        _processed_actions=torch.zeros(3, 2),
        _limits=torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]]),
        _scale=0.5,
        _offset=torch.tensor([[0.0, 0.4]]),
        cfg=SimpleNamespace(alpha=1.0, stand_alpha=0.0, settle_start_s=1.0, settle_duration_s=1.0, settle_residual=0.0),
    )
    StanceJointPositionAction.process_actions(term, torch.ones(3, 2))
    torch.testing.assert_close(term._processed_actions, torch.tensor([[0.5, 0.9], [0.25, 0.65], [0.0, 0.4]]))
    torch.testing.assert_close(term._raw_actions, torch.ones(3, 2))


def test_weakest_support_rejects_an_impulse_and_resets_only_requested_worlds():
    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    forces = torch.zeros(2, 5, 1, 3)
    env = SimpleNamespace(
        scene={
            "fingertip_contact": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=forces)))
        },
        device="cpu",
        num_envs=2,
        step_dt=0.02,
    )
    term = cfg.rewards.weakest_support
    measure = term.func(term, env)
    forces[..., 2] = 1.0
    forces[1, 2] = 0.0
    for _ in range(30):
        scores = measure(env, **term.params)
    torch.testing.assert_close(scores, torch.tensor([2.0, 0.8]))
    forces[1, 2, 0, 2] = 500.0
    assert measure(env, **term.params)[1] < 1.2
    measure.reset(torch.tensor([1]))
    assert measure.load[1].sum() == 0 and measure.load[0].min() > 0.32


def test_omni_uses_the_full_action_range_without_stance_overrides():
    cfg, _ = resolve_task_config("Velocity-Omni-WujiHand2", "z_rl_cfg_entry_point", overrides=[])
    assert tuple(cfg.actions.joint_pos.digit_scale) == (1.0,) * 5
    assert cfg.actions.joint_pos.settle_start_s < 0
    for name in ("weakest_support", "tip_hover", "participation", "twist_error"):
        assert getattr(cfg.rewards, name).weight == 0


def test_five_finger_stop_does_not_override_yaw_or_walking():
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions.stance_actions import (
        StanceJointPositionAction,
    )

    twist = torch.tensor([[0.0, 0.0, 0.42], [0.0, 0.0, 0.0], [0.12, 0.0, 0.0]])
    term = SimpleNamespace(
        _env=SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: twist)),
        _raw_actions=torch.zeros(3, 2),
        _processed_actions=torch.zeros(3, 2),
        _limits=torch.tensor([[[-0.2, 0.2], [-0.25, 0.25]]]),
        _scale=0.5,
        _offset=torch.zeros(3, 2),
        _stand_offset=torch.tensor([-0.1, 0.6]),
        cfg=SimpleNamespace(alpha=0.5, stand_alpha=0.2, settle_start_s=-1.0),
    )
    StanceJointPositionAction.process_actions(term, torch.ones(3, 2))
    torch.testing.assert_close(term._processed_actions, torch.tensor([[0.10, 0.125], [-0.02, 0.05], [0.10, 0.125]]))
    torch.testing.assert_close(term._raw_actions, torch.ones(3, 2))


def test_ground_support_ignores_single_frame_contact_and_resets_per_environment():
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg

    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.rewards import FiveFingerSupport

    force = torch.ones(2, 5, 1, 3)
    command = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.0]])
    tips = SceneEntityCfg("tips", body_names=list("TIMRL"))
    env = SimpleNamespace(
        device="cpu",
        step_dt=0.02,
        num_envs=2,
        scene={"tips": SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=force)))},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    reward = FiveFingerSupport(RewardTermCfg(func=FiveFingerSupport, weight=1.0, params={"sensor_cfg": tips}), env)
    force[0, 2] = 0.0
    for _ in range(30):
        result = reward(env, tips, "twist", 0.2, 0.32, 0.18, 0.32)
    assert result[0] < 0 and result[1] == 2.0
    force[0, 2] = 1.0
    reward(env, tips, "twist", 0.2, 0.32, 0.18, 0.32)
    assert reward.unloaded[0, 2] > 0.5
    reward.reset(torch.tensor([0]))
    assert not reward.unloaded[0].any() and reward.duty[1].min() > 0.5
    assert not reward.moving[0]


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
