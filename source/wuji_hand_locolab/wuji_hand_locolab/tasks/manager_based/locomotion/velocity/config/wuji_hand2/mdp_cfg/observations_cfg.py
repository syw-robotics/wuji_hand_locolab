# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp

from . import ACTION, COMMAND, FINGERS, GAIT_PERIOD, TIP_CONTACT, pair_selectors

LAST_ACTION = ObservationTermCfg(func=mdp.last_action, params={"action_name": ACTION})

TWIST = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": COMMAND})


@configclass
class PolicyCfg(ObservationGroupCfg):
    """Combine gravity, angular velocity, joint state, previous actions and the command into 69 inputs."""

    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03))
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1))
    joint_pos = ObservationTermCfg(
        func=mdp.encoder_joint_pos_normalized,
        params={"asset_cfg": FINGERS},
        noise=UniformNoiseCfg(n_min=-0.015, n_max=0.015),
    )
    joint_vel = ObservationTermCfg(
        func=mdp.JointVelFiniteDifference,
        params={"asset_cfg": FINGERS, "lowpass_cutoff_hz": 100.0},
        scale=0.25,
        noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
    )
    last_action = LAST_ACTION
    command = TWIST

    def __post_init__(self) -> None:
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CriticCfg(ObservationGroupCfg):
    """Add noise-free root velocity, height and fingertip state for the critic."""

    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel)
    joint_pos = ObservationTermCfg(func=mdp.joint_pos_limit_normalized, params={"asset_cfg": FINGERS}, clip=(-1.0, 1.0))
    joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": FINGERS}, scale=0.25)
    last_action = LAST_ACTION
    command = TWIST
    base_lin_vel = ObservationTermCfg(func=mdp.root_link_lin_vel_b)
    root_height = ObservationTermCfg(func=mdp.root_clearance)
    fingertip_contact = ObservationTermCfg(func=mdp.fingertip_contact, params={"sensor_cfg": TIP_CONTACT})
    fingertip_height = ObservationTermCfg(func=mdp.fingertip_clearance)
    fingertip_pos = ObservationTermCfg(func=mdp.fingertip_pos_b)
    fingertip_air_time = ObservationTermCfg(func=mdp.fingertip_air_time, params={"sensor_cfg": TIP_CONTACT})

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    """Noisy inputs for the actor and privileged ones for the critic."""

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class BipedPolicyCfg(ObservationGroupCfg):
    """Combine root motion, the velocity command, gait phase, joint state and previous actions into 71 inputs."""

    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.12, n_max=0.12))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.008, n_max=0.008))
    command = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": COMMAND})
    phase = ObservationTermCfg(func=mdp.biped.walking_clock, params={"command_name": COMMAND, "period": GAIT_PERIOD})
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": FINGERS}, noise=UniformNoiseCfg(n_min=-0.008, n_max=0.008)
    )
    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": FINGERS},
        noise=UniformNoiseCfg(n_min=-0.65, n_max=0.65),
        scale=0.1,
    )
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self) -> None:
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class BipedCriticCfg(BipedPolicyCfg):
    """The actor's inputs without noise, plus root velocity, root height and the ground load of each walking finger."""

    base_lin_vel = ObservationTermCfg(func=mdp.root_link_lin_vel_b)
    base_height = ObservationTermCfg(func=mdp.root_clearance)
    load = ObservationTermCfg(func=mdp.biped.foot_forces, params={"sensor_cfg": pair_selectors("IM")[0]}, scale=0.1)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.enable_corruption = False


@configclass
class BipedObservationsCfg:
    """Noisy inputs for the actor and privileged ones for the critic."""

    policy: BipedPolicyCfg = BipedPolicyCfg()
    critic: BipedCriticCfg = BipedCriticCfg()
