# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from locolab.tasks.manager_based.locomotion.velocity import mdp

from .....mdp import biped, root_clearance, root_link_lin_vel_b
from .. import COMMAND, FINGERS
from . import PERIOD, pair_selectors


@configclass
class ActorCfg(ObservationGroupCfg):
    """Combine root motion, the velocity command, gait phase, joint state and previous actions into 71 inputs."""

    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.12, n_max=0.12))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.008, n_max=0.008))
    command = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": COMMAND})
    phase = ObservationTermCfg(func=biped.walking_clock, params={"command_name": COMMAND, "period": PERIOD})
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": FINGERS}, noise=UniformNoiseCfg(n_min=-0.008, n_max=0.008)
    )
    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel, params={"asset_cfg": FINGERS}, noise=UniformNoiseCfg(n_min=-0.65, n_max=0.65), scale=0.1
    )
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class ValueCfg(ActorCfg):
    """The actor's inputs without noise, plus root velocity, root height and the ground load of each walking finger."""

    base_lin_vel = ObservationTermCfg(func=root_link_lin_vel_b)
    base_height = ObservationTermCfg(func=root_clearance)
    load = ObservationTermCfg(func=biped.foot_forces, params={"sensor_cfg": pair_selectors("IM")[0]}, scale=0.1)

    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False


@configclass
class BipedObservationsCfg:
    """Noisy inputs for the actor and privileged ones for the critic."""

    policy: ActorCfg = ActorCfg()
    critic: ValueCfg = ValueCfg()
