# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Five-finger support scene shared by walking, ground rolls and recovery."""

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass

from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_common import fingertip_frames_cfg
from wuji_hand_locolab.assets.robots.wuji.Hand2.hand2_free import WUJI_HAND2_FREE_CFG

from .base_env_cfg import GROUND, HandBaseEnvCfg, HandSceneCfg
from .mdp_cfg import EventsCfg, PlayEventsCfg


@configclass
class HandLocoSceneCfg(HandSceneCfg):
    """Free hand with fingertip frames and contact sensors on the fingertips and the palm."""

    robot: ArticulationCfg = WUJI_HAND2_FREE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sites: FrameTransformerCfg = fingertip_frames_cfg(robot)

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

    def set_imu_delay(self, steps: int) -> None:
        """Delay only the actor's IMU channels, leaving the critic's state current."""
        for term in (self.observations.policy.projected_gravity, self.observations.policy.base_ang_vel):
            term.delay_min_lag = term.delay_max_lag = steps

    def configure_play(self) -> None:
        """Keep reset noise and disable domain randomization and external pushes."""
        super().configure_play()
        self.events = PlayEventsCfg(
            reset_base=self.events.reset_base, reset_robot_joints=self.events.reset_robot_joints
        )
