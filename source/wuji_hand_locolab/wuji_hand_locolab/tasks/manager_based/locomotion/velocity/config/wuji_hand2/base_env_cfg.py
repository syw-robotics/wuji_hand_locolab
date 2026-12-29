# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Scene, timing and play settings shared by the Wuji Hand 2 locomotion tasks."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import RewardTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.io import load_yaml
from isaaclab.visualizers import VisualizerCfg

from isaaclab_newton.envs.mdp import zero_reward_on_solver_fault

from locolab.utils.scene import white_sky_light_cfg
from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp.actions.legacy import playback_action_cfg
from wuji_hand_locolab.utils.physics import LocomotionPhysicsCfg

GROUND = "/World/Ground"


@configclass
class HandSceneCfg(InteractiveSceneCfg):
    """Provide flat ground and lighting for both floating hand models."""

    env_spacing: float = 1.0
    ground = AssetBaseCfg(prim_path=GROUND, spawn=sim_utils.GroundPlaneCfg())
    sky_light: AssetBaseCfg = white_sky_light_cfg()


class HandPlayMixin:
    """Apply play overrides after the task has initialized its training configuration.

    List the mixin before the task config in the bases. Its ``__post_init__`` then wraps the complete training
    initialization and calls ``configure_play`` last.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.configure_play()


@configclass
class HandBaseEnvCfg(ManagerBasedRLEnvCfg):
    """Shared free-base simulation, independent of the motion objective."""

    seed: int = 42

    def __post_init__(self) -> None:
        # This term must run after the rewards added by each task, including derived gaits.
        self.rewards.solver_fault = RewardTermCfg(func=zero_reward_on_solver_fault, weight=1.0)
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = LocomotionPhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.45, -0.45, 0.35), lookat=(0.0, 0.0, 0.05))

    def configure_play(self) -> None:
        """Run one environment with noise-free policy observations. Subclasses add their own play settings."""
        self.play_mode()
        self.scene.num_envs = 1

    def _playback_fields(self) -> tuple[str, ...]:
        """List the saved fields that affect the policy's inputs and actuator targets."""
        return (
            "decimation",
            "sim.dt",
            "sim.render_interval",
            # JointPositionAction uses the initial joint angles when use_default_offset is set.
            "scene.robot.init_state.joint_pos",
            # Both normalized encoder readings and position targets depend on the soft range.
            "scene.robot.soft_joint_pos_limit_factor",
            "observations.policy.joint_vel.scale",
            "observations.policy.joint_vel.params.lowpass_cutoff_hz",
            "actions.joint_pos.scale",
            "actions.joint_pos.clip",
            "actions.joint_pos.offset",
            "actions.joint_pos.use_default_offset",
            "actions.joint_pos.alpha",
            "actions.joint_pos.digit_scale",
            "actions.joint_pos.stand_alpha",
            "actions.joint_pos.stand_offset",
            "actions.joint_pos.no_load_speed",
            "actions.joint_pos.settle_start_s",
            "actions.joint_pos.settle_duration_s",
            "actions.joint_pos.settle_residual",
            "observations.policy.projected_gravity.delay_min_lag",
            "observations.policy.projected_gravity.delay_max_lag",
            "observations.policy.base_ang_vel.delay_min_lag",
            "observations.policy.base_ang_vel.delay_max_lag",
        )

    def restore_checkpoint(
        self, checkpoint: str | Path | list[Path], hydra_args: list[str], *, for_play: bool = False
    ) -> dict[str, bool] | None:
        """Restore play settings and tell Z-RL to load just the actor and iteration.

        CLI overrides and play events take precedence. Training keeps Z-RL's full resume behavior.
        Standalone checkpoints without a Z-RL configuration use the task defaults. A batch recorded in
        one simulation must share its settings.
        """
        checkpoints = checkpoint if isinstance(checkpoint, list) else [checkpoint]
        paths = dict.fromkeys(Path(item).parent / "params" / "env.yaml" for item in checkpoints)
        configs = []
        for path in paths:
            saved = (load_yaml(str(path)) or {}) if path.is_file() else {}
            if "pair" in saved and saved["pair"] != getattr(self, "pair", None):
                raise ValueError(f"{path} uses a different walking pair. Select the matching preset.")
            rewards = saved.get("rewards") or {}
            for term, selectors, target in (
                ("flip_rate", ("axis",), "roll axis"),
                ("launch", ("forward", "yaw"), "jump target"),
                ("tracking", ("motion",), "balance motion"),
            ):
                params = (rewards.get(term) or {}).get("params", {})
                current = getattr(self.rewards, term, None)
                if any(key in params and (current is None or params[key] != current.params[key]) for key in selectors):
                    raise ValueError(f"{path} uses a different {target}. Match the saved preset and reward overrides.")
            configs.append(saved)
        if not for_play:
            return None
        # Validate all settings before changing the controller or any other part of the scene.
        action = playback_action_cfg(self.actions.joint_pos, configs)
        overrides = {arg.lstrip("+").partition("=")[0] for arg in hydra_args}
        changes = []
        for path in self._playback_fields():
            *parents, field = path.split(".")
            obj, sources = self, configs
            for key in parents:
                obj = obj[key] if isinstance(obj, dict) else getattr(obj, key)
                sources = [source.get(key) or {} for source in sources]
            if obj is self.actions.joint_pos:
                obj = action
            target = obj if isinstance(obj, dict) else vars(obj)
            if field not in target:
                continue
            name = f"env.{path}"
            if any(key == name or key.startswith(name + ".") or name.startswith(key + ".") for key in overrides):
                continue
            values = [source.get(field, target[field]) for source in sources]
            if any(value != values[0] for value in values[1:]):
                raise ValueError(f"Checkpoints disagree on {name}. Record them separately or override that field.")
            changes.append((target, field, values[0]))
        self.actions.joint_pos = action
        for target, field, value in changes:
            target[field] = value
        return {"actor": True, "iteration": True}
