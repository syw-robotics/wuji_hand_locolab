# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity specialists using the flat hand's observation, action and contact model."""

from isaaclab.utils import configclass

from .base_env_cfg import HandPlayMixin
from .flat_env_cfg import WujiHand2FlatEnvCfg
from .mdp_cfg import TWIST_STAGES, CommandsCfg, ManeuverRewardsCfg, SmoothRewardsCfg, maneuver_commands


@configclass
class WujiHand2ManeuverEnvCfg(WujiHand2FlatEnvCfg):
    """Flat walking without the command curriculum, with more weight on planar tracking and less on the action rate."""

    rewards: ManeuverRewardsCfg = ManeuverRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.curriculum = None
        self.rewards.track_planar_velocity.weight = 3.0
        self.rewards.action_rate_l2.weight = -0.04


@configclass
class WujiHand2ForwardEnvCfg(WujiHand2ManeuverEnvCfg):
    """Walk straight along +X, toward the fingers."""

    commands: CommandsCfg = maneuver_commands(0.12, 0.0, 0.0)


@configclass
class WujiHand2ForwardEnvCfg_PLAY(HandPlayMixin, WujiHand2ForwardEnvCfg):
    pass


@configclass
class WujiHand2BackwardEnvCfg(WujiHand2ManeuverEnvCfg):
    """Walk straight along -X, with the wrist leading."""

    commands: CommandsCfg = maneuver_commands(-0.09, 0.0, 0.0)


@configclass
class WujiHand2BackwardEnvCfg_PLAY(HandPlayMixin, WujiHand2BackwardEnvCfg):
    pass


@configclass
class WujiHand2StrafeEnvCfg(WujiHand2ManeuverEnvCfg):
    """Sidestep along +Y, toward the thumb side, without turning."""

    commands: CommandsCfg = maneuver_commands(0.0, 0.08, 0.0)


@configclass
class WujiHand2StrafeEnvCfg_PLAY(HandPlayMixin, WujiHand2StrafeEnvCfg):
    pass


@configclass
class WujiHand2PivotEnvCfg(WujiHand2ManeuverEnvCfg):
    """Turn counterclockwise, seen from above, with the mount origin in place."""

    commands: CommandsCfg = maneuver_commands(0.0, 0.0, 0.42)


@configclass
class WujiHand2PivotEnvCfg_PLAY(HandPlayMixin, WujiHand2PivotEnvCfg):
    pass


@configclass
class WujiHand2ArcEnvCfg(WujiHand2ManeuverEnvCfg):
    """Walk forward on a left-hand arc. Speed over yaw rate gives a radius of about 0.26 m."""

    commands: CommandsCfg = maneuver_commands(0.1, 0.0, 0.38)


@configclass
class WujiHand2ArcEnvCfg_PLAY(HandPlayMixin, WujiHand2ArcEnvCfg):
    pass


@configclass
class WujiHand2OmniEnvCfg(WujiHand2ManeuverEnvCfg):
    """One policy for the full final command range, including changes of direction and stops."""

    def __post_init__(self) -> None:
        super().__post_init__()
        ranges = self.commands.twist.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = TWIST_STAGES[-1]


@configclass
class WujiHand2OmniEnvCfg_PLAY(HandPlayMixin, WujiHand2OmniEnvCfg):
    pass


@configclass
class WujiHand2SmoothEnvCfg(WujiHand2ForwardEnvCfg):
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
class WujiHand2SmoothEnvCfg_PLAY(HandPlayMixin, WujiHand2SmoothEnvCfg):
    pass


@configclass
class WujiHand2OmniSmoothEnvCfg(WujiHand2OmniEnvCfg):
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
class WujiHand2OmniSmoothEnvCfg_PLAY(HandPlayMixin, WujiHand2OmniSmoothEnvCfg):
    pass


@configclass
class WujiHand2FiveFingerEnvCfg(WujiHand2ForwardEnvCfg):
    """Walk forward with repeated ground support from all five fingertips."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.participation.weight = 2.0
        self.rewards.twist_error.weight = -0.65


@configclass
class WujiHand2FiveFingerEnvCfg_PLAY(HandPlayMixin, WujiHand2FiveFingerEnvCfg):
    pass
