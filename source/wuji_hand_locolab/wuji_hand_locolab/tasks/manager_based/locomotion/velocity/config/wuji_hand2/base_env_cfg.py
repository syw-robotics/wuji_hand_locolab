# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Scene, timing and play settings shared by the Wuji Hand 2 locomotion tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from locolab.utils.scene import white_sky_light_cfg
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
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = LocomotionPhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.45, -0.45, 0.35), lookat=(0.0, 0.0, 0.05))

    def configure_play(self) -> None:
        """Run one environment with noise-free policy observations. Subclasses add their own play settings."""
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False
