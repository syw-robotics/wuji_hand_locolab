# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Scene, timing and play settings shared by the Wuji Hand 2 locomotion tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from locolab.utils.scene import white_sky_light_cfg
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2 import fingertip_frames_cfg
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import FREE_XML, WUJI_HAND2_FREE_CFG
from wuji_hand_locolab.utils.physics import LocomotionPhysicsCfg

from .mdp_cfg import EventsCfg, PlayEventsCfg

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


@configclass
class HandLocoSceneCfg(HandSceneCfg):
    """Free hand with fingertip frames and contact sensors on the fingertips and the palm."""

    robot: ArticulationCfg = WUJI_HAND2_FREE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sites: FrameTransformerCfg = fingertip_frames_cfg(FREE_XML)

    fingertip_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_.*_distal",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
        track_air_time=True,
    )

    palm_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_(mount|wrist)",
        filter_shape_prim_expr=[f"{GROUND}/.*"],
        update_period=0.0,
    )


@configclass
class FreeHandEnvCfg(HandBaseEnvCfg):
    """Randomized WH120 hand on flat ground, the common base of the walking, roll and recovery tasks."""

    scene: HandLocoSceneCfg = HandLocoSceneCfg(num_envs=4096)
    events: EventsCfg = EventsCfg()

    def configure_play(self) -> None:
        """Keep reset noise and disable domain randomization and external pushes."""
        super().configure_play()
        self.events = PlayEventsCfg(
            reset_base=self.events.reset_base, reset_robot_joints=self.events.reset_robot_joints
        )
