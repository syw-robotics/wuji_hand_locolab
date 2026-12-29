# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Record and score Wuji Hand 2 policies in LocoLab using the play or training environment.

Each checkpoint gets one selected trace, its metrics and an optional video rendered from the recorded poses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

# MuJoCo selects its GL backend on import, including indirect imports through the asset viewer.
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm
from isaaclab.utils import configclass

from isaaclab_tasks.utils.hydra import setup_preset_cli

import locolab.tasks  # noqa: F401
from locolab.entrypoints.common.playback import resolve_play_config
from locolab.utils.mdp2.backend import make_mdp_env, wrap_z_rl_env
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import HAND2_JOINT_SDK_NAMES
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free_actuators import NO_LOAD_SPEED
from wuji_hand_locolab.utils.locomotion.metrics import evaluate_trace
from wuji_hand_locolab.utils.locomotion.rollout import (
    command_course,
    load_command_course,
    registered_tasks,
    save_trial_metrics,
    simulate,
)

OMNI = "Velocity-Omni-WujiHand2"


class JointLimits(RecorderTerm):
    """Track physical joint clearance and speed throughout the motion, including the terminal physics step."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        hand = env.scene["robot"]
        self.data = hand.data
        ids, names = hand.find_joints(HAND2_JOINT_SDK_NAMES, preserve_order=True)
        self.ids = torch.tensor(ids, device=env.device)
        self.lower, self.upper = self.data.joint_pos_limits.torch[:, self.ids].unbind(-1)
        speeds = getattr(env.cfg.actions.joint_pos, "no_load_speed", None) or NO_LOAD_SPEED
        self.no_load_speed = torch.tensor([speeds[name] for name in names], device=env.device)

    def record_pre_step(self):
        """Include the initial pose even if the first action moves the joint back into range."""
        self.margin = self._clearance()
        self.peak_speed_ratio = self._speed_ratio()
        self.above_no_load = torch.zeros_like(self.peak_speed_ratio)
        return None, None

    def record_post_physics_decimation_step(self):
        """Update before auto-reset so a brief impact cannot disappear between two video frames."""
        self.margin = self.margin.minimum(self._clearance())
        speed = self._speed_ratio()
        self.peak_speed_ratio = self.peak_speed_ratio.maximum(speed)
        # Each completed physics step contributes once, excluding the shared interval boundary.
        self.above_no_load.add_(speed > 1.0)
        return None, None

    def _clearance(self):
        q = self.data.joint_pos.torch[:, self.ids]
        return (q - self.lower).minimum(self.upper - q)

    def _speed_ratio(self):
        return self.data.joint_vel.torch[:, self.ids].abs() / self.no_load_speed


@configclass
class JointRecordersCfg(RecorderManagerBaseCfg):
    """The rollout trace owns the samples. No separate Isaac Lab dataset is needed."""

    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False
    joint_limits = RecorderTermCfg(class_type=JointLimits)


def configure(args: argparse.Namespace, cfg) -> None:
    """Apply trial settings in place and fix the reset pose for a single trial."""
    cfg.seed = args.seed
    cfg.recorders = JointRecordersCfg()
    # Freeze training schedules during evaluation, including randomized stress trials.
    task = args.task.removesuffix("-Play")
    if task in (OMNI, "Flip-WujiHand2"):
        cfg.curriculum = None
    # Cover one policy period even when a checkpoint overrides the physics rate.
    if hasattr(cfg.scene, "ground_contact"):
        cfg.scene.ground_contact.history_length = cfg.decimation
    if args.num_envs == 1:
        pose = {}
        if args.task.startswith("Push-"):
            cfg.events.reset_object.params["pose_range"] = {}
        if args.task.startswith("Recovery"):
            low, high = cfg.events.reset_base.params["pose_range"]["roll"]
            mid = (low + high) / 2
            pose = {"roll": (mid, mid)}
        cfg.events.reset_base.params.update(pose_range=pose, velocity_range={})
        cfg.events.reset_robot_joints.params.update(position_range=(0.0, 0.0), velocity_range=(0.0, 0.0))
    if hasattr(cfg.commands, "twist"):
        cfg.commands.twist.debug_vis = False
    if task == OMNI:
        command = cfg.commands.twist
        vx, vy, yaw = args.twist
        command.rel_standing_envs = 0.0
        command.ranges.lin_vel_x = (vx, vx)
        command.ranges.lin_vel_y = (vy, vy)
        command.ranges.ang_vel_z = (yaw, yaw)


def main() -> None:
    """Score all checkpoints in one simulation, then render the selected trials after closing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(agent="z_rl_cfg_entry_point", mdp_backend="torch", motion_file=None, evaluate=True)
    parser.add_argument("--task", required=True, choices=registered_tasks())
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    command = parser.add_mutually_exclusive_group()
    command.add_argument(
        "--twist",
        type=float,
        nargs=3,
        metavar=("VX", "VY", "WZ"),
        help="Hold a body-frame velocity in m/s, m/s and rad/s (default 0.12 0 0).",
    )
    command.add_argument("--course", action="store_true", help="Sample four five-second Omni commands.")
    command.add_argument("--course-file", type=Path, help="Replay a 20-second CSV of velocity commands in each trial.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num_envs", "--trials", type=int, default=1, help="Use multiple randomized resets and report each trial."
    )
    parser.add_argument(
        "--train_env_cfg",
        action="store_true",
        help="Use the registered training environment, including its randomization, for inference.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--no-video", action="store_true")
    video.add_argument("--clean", action="store_true", help="Render without diagnostic overlays.")
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    for checkpoint in args.checkpoint:
        if not (checkpoint.parent / "params/env.yaml").is_file():
            warnings.warn(f"{checkpoint} has no params/env.yaml. Using task defaults and CLI overrides.", stacklevel=2)
    if args.num_envs <= 0:
        parser.error("Use a positive number of trials.")
    if (args.course or args.course_file or args.twist is not None) and args.task != OMNI:
        parser.error("Only Omni accepts --twist, --course or --course-file.")
    if args.twist is None:
        args.twist = (0.12, 0.0, 0.0)
    if not np.isfinite(args.twist).all():
        parser.error("All three velocities must be finite.")
    if len({p.stem for p in args.checkpoint}) != len(args.checkpoint):
        parser.error("Each checkpoint needs a distinct filename within an output directory.")
    # LocoLab resolves args.task in place. Keep the training ID for metrics and video labels.
    task = args.task
    cfg, agent_cfg = resolve_play_config(args, overrides)
    load_cfg = cfg.restore_checkpoint(args.checkpoint, overrides, for_play=True)
    configure(args, cfg)
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    results = []
    with launch_simulation(cfg, args):
        from z_rl.runners import OnPolicyRunner

        env = wrap_z_rl_env(make_mdp_env(args.task, cfg, args.mdp_backend), clip_actions=agent_cfg.clip_actions)
        try:
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
            dt = env.unwrapped.step_dt
            course = None
            if args.course_file:
                course = load_command_course(args.course_file, env.num_envs, dt)
            elif args.course:
                course = command_course(env.num_envs, args.seed)
            steps = min(env.max_episode_length, round((20 if course is not None else 8) / dt))
            for ckpt in args.checkpoint:
                dst = output / ckpt.stem
                dst.mkdir(parents=True, exist_ok=True)
                env.unwrapped.seed(args.seed)
                runner.load(str(ckpt.resolve(strict=True)), load_cfg=load_cfg, map_location="cpu")
                policy = runner.get_inference_policy(device=env.device)
                traces = simulate(env, policy, steps, course)
                trials = [evaluate_trace(task, t, course=course is not None) for t in traces]
                for trial in trials:
                    if "min_margin_joint_index" in trial:
                        trial["min_margin_joint"] = HAND2_JOINT_SDK_NAMES[trial["min_margin_joint_index"]]
                i, result = save_trial_metrics(dst, trials)
                trace = traces[i]
                label = f"   /   trial {i + 1} of {len(trials)}" if len(trials) > 1 else ""
                with ckpt.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                settings = ckpt.parent / "params/env.yaml"
                result.update(
                    env_yaml_sha256=hashlib.sha256(settings.read_bytes()).hexdigest() if settings.is_file() else None,
                    checkpoint=str(ckpt),
                    checkpoint_sha256=digest,
                    task=task,
                    train_env_cfg=args.train_env_cfg,
                    seed=args.seed,
                    overrides=overrides,
                    physics_dt_s=cfg.sim.dt,
                    decimation=cfg.decimation,
                    imu_lag_steps={
                        name: [term.delay_min_lag, term.delay_max_lag]
                        for name in ("projected_gravity", "base_ang_vel")
                        if (term := getattr(cfg.observations.policy, name, None)) is not None
                    },
                    num_envs=env.num_envs,
                    iteration=runner.current_learning_iteration,
                )
                print("ROLLOUT", json.dumps(result), flush=True)
                np.savez_compressed(dst / "trace.npz", **trace)
                (dst / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                if not args.no_video:
                    results.append((dst, trace, runner.current_learning_iteration, label))
        finally:
            env.close()
    if not args.no_video:
        from locolab.utils.viewer.assets import robot_mjcf_path
        from wuji_hand_locolab.utils.locomotion.video import render

        model_path = robot_mjcf_path(cfg.scene.robot)
        cube_path = robot_mjcf_path(cfg.scene.object) if hasattr(cfg.scene, "object") else None
        for dst, trace, iteration, label in results:
            render(
                trace,
                dst / "rollout.mp4",
                args.ffmpeg,
                iteration,
                model_path,
                label,
                cube_path=cube_path,
                clean=args.clean,
            )


if __name__ == "__main__":
    main()
