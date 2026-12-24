# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity specialists using the flat hand's observation, action and contact model."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp

from ...mdp.rewards import GroundTwistTracking, SmoothedTwistTracking
from .base_env_cfg import HandPlayMixin
from .flat_env_cfg import WujiHand2FlatEnvCfg
from .mdp_cfg import COMMAND
from .mdp_cfg.commands_cfg import TWIST_STAGES, CommandsCfg
from .mdp_cfg.rewards_cfg import RewardsCfg


def maneuver_commands(vx: float, vy: float, yaw: float) -> CommandsCfg:
    """Hold a body-frame twist (vx and vy in m/s, yaw rate in rad/s) for an entire episode."""
    commands = CommandsCfg()
    twist = commands.twist
    twist.rel_standing_envs = 0.0
    twist.ranges.lin_vel_x = (vx, vx)
    twist.ranges.lin_vel_y = (vy, vy)
    twist.ranges.ang_vel_z = (yaw, yaw)
    return commands


@configclass
class ManeuverRewardsCfg(RewardsCfg):
    """Track twist over a gait cycle to tolerate brief velocity changes at touchdown."""

    ground_twist = RewardTermCfg(
        func=GroundTwistTracking,
        weight=0.0,
        params={"command_name": COMMAND, "planar_std": 0.03, "yaw_std": 0.06, "time_constant": 0.5},
    )
    smooth_twist = RewardTermCfg(
        func=SmoothedTwistTracking,
        weight=3.0,
        params={"command_name": COMMAND, "planar_std": 0.04, "yaw_std": 0.12, "time_constant": 0.18},
    )


@configclass
class ManeuverEnvCfg(WujiHand2FlatEnvCfg):
    """Flat walking without the command curriculum, with more weight on planar tracking and less on the action rate."""

    rewards: ManeuverRewardsCfg = ManeuverRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.curriculum = None
        self.rewards.track_planar_velocity.weight = 3.0
        self.rewards.action_rate_l2.weight = -0.04


@configclass
class ForwardEnvCfg(ManeuverEnvCfg):
    """Walk straight along +X, toward the fingers."""

    commands: CommandsCfg = maneuver_commands(0.12, 0.0, 0.0)


@configclass
class ForwardEnvCfg_PLAY(HandPlayMixin, ForwardEnvCfg):
    pass


@configclass
class BackwardEnvCfg(ManeuverEnvCfg):
    """Walk straight along -X, with the wrist leading."""

    commands: CommandsCfg = maneuver_commands(-0.09, 0.0, 0.0)


@configclass
class BackwardEnvCfg_PLAY(HandPlayMixin, BackwardEnvCfg):
    pass


@configclass
class StrafeEnvCfg(ManeuverEnvCfg):
    """Sidestep along +Y, toward the thumb side, without turning."""

    commands: CommandsCfg = maneuver_commands(0.0, 0.08, 0.0)


@configclass
class StrafeEnvCfg_PLAY(HandPlayMixin, StrafeEnvCfg):
    pass


@configclass
class PivotEnvCfg(ManeuverEnvCfg):
    """Turn counterclockwise, seen from above, with the mount origin in place."""

    commands: CommandsCfg = maneuver_commands(0.0, 0.0, 0.42)


@configclass
class PivotEnvCfg_PLAY(HandPlayMixin, PivotEnvCfg):
    pass


@configclass
class ArcEnvCfg(ManeuverEnvCfg):
    """Walk forward on a left-hand arc. Speed over yaw rate gives a radius of about 0.26 m."""

    commands: CommandsCfg = maneuver_commands(0.1, 0.0, 0.38)


@configclass
class ArcEnvCfg_PLAY(HandPlayMixin, ArcEnvCfg):
    pass


@configclass
class OmniEnvCfg(ManeuverEnvCfg):
    """One policy for the full final command range, including changes of direction and stops."""

    def __post_init__(self) -> None:
        super().__post_init__()
        ranges = self.commands.twist.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = TWIST_STAGES[-1]


@configclass
class OmniEnvCfg_PLAY(HandPlayMixin, OmniEnvCfg):
    pass


@configclass
class SmoothRewardsCfg(ManeuverRewardsCfg):
    """Adds costs on uneven action increments and on joint acceleration."""

    smoothness = RewardTermCfg(func=mdp.action_smoothness_l2, weight=-0.04)
    joint_acc = RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.6e-6)


@configclass
class SmoothEnvCfg(ForwardEnvCfg):
    """Walk forward with slower action filtering and penalties on abrupt joint acceleration."""

    rewards: SmoothRewardsCfg = SmoothRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.alpha = 0.25
        self.rewards.action_rate_l2.weight = -0.06
        self.rewards.joint_vel_l2.weight = -0.002
        self.rewards.track_planar_velocity.weight = 4.0
        self.rewards.track_yaw_rate.weight = 1.5
        self.rewards.fingertip_slip.weight = -13.0
        self.rewards.swing_clearance.weight = -60.0


@configclass
class SmoothEnvCfg_PLAY(HandPlayMixin, SmoothEnvCfg):
    pass


@configclass
class OmniSmoothEnvCfg(OmniEnvCfg):
    """Follow the full command range with a slower action filter and the smoothness costs, weighted for this task."""

    rewards: SmoothRewardsCfg = SmoothRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.alpha = 0.32
        self.rewards.joint_acc.weight = -1.5e-6
        self.rewards.smoothness.weight = -0.035
        self.rewards.action_rate_l2.weight = -0.06
        self.rewards.joint_vel_l2.weight = -0.0016
        self.rewards.track_planar_velocity.weight = 4.0
        self.rewards.track_yaw_rate.weight = 1.3
        self.rewards.fingertip_slip.weight = -11.0
        self.rewards.swing_clearance.weight = -60.0
        self.rewards.smooth_twist.weight = 2.5
        self.rewards.excess_swing_tips.weight = -4.0
        self.rewards.com_over_support.weight = 1.2


@configclass
class OmniSmoothEnvCfg_PLAY(HandPlayMixin, OmniSmoothEnvCfg):
    pass


@configclass
class FiveFingerEnvCfg(ForwardEnvCfg):
    """Walk forward with repeated ground support from all five fingertips."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.participation.weight = 2.0
        self.rewards.twist_error.weight = -0.65


@configclass
class FiveFingerEnvCfg_PLAY(HandPlayMixin, FiveFingerEnvCfg):
    pass
