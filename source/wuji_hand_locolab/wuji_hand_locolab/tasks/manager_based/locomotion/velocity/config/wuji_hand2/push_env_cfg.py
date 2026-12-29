# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fingertip walking with a free cube in front of the hand."""

from isaaclab.assets import RigidObjectCfg
from isaaclab.envs.mdp import action_l2
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from wuji_hand_locolab.assets.objects.cube.cube import REORIENT_CUBE_CFG
from wuji_hand_locolab.tasks.manager_based.manipulation.reorient.mdp.observations import object_pos_b

from .base_env_cfg import HandPlayMixin
from .free_env_cfg import FreeHandEnvCfg, HandLocoSceneCfg
from .mdp_cfg import ActionsCfg, CommandsCfg, ObservationsCfg, RewardsCfg, TerminationsCfg

SPEED = 0.14


@configclass
class PushSceneCfg(HandLocoSceneCfg):
    """Use the same 54 mm cube as in-hand reorientation."""

    object: RigidObjectCfg = REORIENT_CUBE_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Cube", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.20, 0.02, 0.028))
    )


@configclass
class PushRewardsCfg(RewardsCfg):
    """Add the motion of the cube itself to the shared walking objective."""

    # Give a dense approach reward before the first contact, even from a stationary start.
    approach = RewardTermCfg(
        func=mdp.forward_speed, weight=5.0, params={"asset_cfg": SceneEntityCfg("robot"), "speed": SPEED}
    )
    cube_speed = RewardTermCfg(
        func=mdp.forward_speed, weight=16.0, params={"asset_cfg": SceneEntityCfg("object"), "speed": SPEED}
    )

    action_l2 = RewardTermCfg(func=action_l2, weight=-0.20)

    def __post_init__(self) -> None:
        self.joint_pos_limits.weight = -30.0


@configclass
class WujiHand2PushEnvCfg(FreeHandEnvCfg):
    """Approach and push the cube along +X with its position observed in the mount frame."""

    scene: PushSceneCfg = PushSceneCfg(num_envs=4096)
    rewards: PushRewardsCfg = PushRewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 4.0
        self.actions.joint_pos.alpha = 0.32
        for group in (self.observations.policy, self.observations.critic):
            group.cube = ObservationTermCfg(func=object_pos_b)
        command = self.commands.twist
        command.rel_standing_envs = 0.0
        command.ranges.lin_vel_x = (SPEED, SPEED)
        command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
        self.events.push_robot = None
        self.events.reset_base.params["pose_range"]["yaw"] = (-0.05, 0.05)
        self.events.reset_object = EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("object"), "pose_range": {"y": (-0.008, 0.008)}, "velocity_range": {}},
        )

    def configure_play(self) -> None:
        """Retain the rigid cube reset when disabling randomization for playback."""
        reset_object = self.events.reset_object
        super().configure_play()
        self.events.reset_object = reset_object


@configclass
class WujiHand2PushEnvCfg_PLAY(HandPlayMixin, WujiHand2PushEnvCfg):
    def extend_viewer_mjcf(self, env, spec):
        from wuji_hand_locolab.utils.viewer import extend_push_viewer

        return extend_push_viewer(env, spec)
