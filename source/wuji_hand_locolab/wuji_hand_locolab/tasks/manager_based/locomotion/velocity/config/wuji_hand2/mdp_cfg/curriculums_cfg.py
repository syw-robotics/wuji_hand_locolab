# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.
#
# Copyright (c) 2026, The Loco Lab Project Developers.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.envs.mdp import modify_reward_weight
from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

import wuji_hand_locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.utils.curriculum import ResumableCurriculumTermCfg

from . import COMMAND
from .commands_cfg import TWIST_STAGES

TWIST_STAGE_STEPS = (0, 96_000, 256_000)


def reward_schedule(steps: int, **weights: float) -> dict[str, CurriculumTermCfg]:
    """Apply the final costs after the policy has learned to move, in control steps."""
    return {
        name: CurriculumTermCfg(
            func=modify_reward_weight, params={"term_name": name, "weight": weight, "num_steps": steps}
        )
        for name, weight in weights.items()
    }


def twist_stages(steps: tuple[int, ...]) -> list[dict]:
    """Bind each command range to its first control step for the resumable curriculum."""
    return [
        {"step": step, "lin_vel_x": vx, "lin_vel_y": vy, "ang_vel_z": yaw_rate}
        for step, (vx, vy, yaw_rate) in zip(steps, TWIST_STAGES, strict=True)
    ]


@configclass
class CurriculumCfg:
    """Widens the command ranges in stages. A resumed run continues with the saved ranges and step count."""

    command_vel = ResumableCurriculumTermCfg(
        func=mdp.command_velocity_stages,
        params={"command_name": COMMAND, "stages": twist_stages(TWIST_STAGE_STEPS)},
    )


@configclass
class CurlCurriculumCfg:
    """Reduce action scales on the three unused digits as a policy learns to keep them curled."""

    free_motion = ResumableCurriculumTermCfg(func=mdp.reduce_free_motion, params={"steps": 0})
