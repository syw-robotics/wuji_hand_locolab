# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Register the Wuji Hand 2 walking tasks."""

from locolab.utils.gym_registration import register_manager_based_rl_env

from . import agents

register_manager_based_rl_env(
    task_id="Velocity-Flat-WujiHand2",
    env_cfg_module=f"{__name__}.flat_env_cfg",
    env_cfg_name="WujiHand2FlatEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2LocoPPORunnerCfg",
    },
)

for maneuver in ("Forward", "FiveFinger", "Smooth", "Backward", "Strafe", "Pivot", "Arc", "Omni", "OmniSmooth"):
    register_manager_based_rl_env(
        task_id=f"Velocity-{maneuver}-WujiHand2",
        env_cfg_module=f"{__name__}.maneuver_env_cfg",
        env_cfg_name=f"WujiHand2{maneuver}EnvCfg",
        agent_cfg_entry_points={
            "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2{maneuver}PPORunnerCfg",
        },
    )

for pair, variant in (
    ("IM", "IndexMiddle"),
    ("MR", "MiddleRing"),
    ("IM-High", "IndexMiddleHigh"),
    ("MR-High", "MiddleRingHigh"),
    ("IM-Curl", "IndexMiddleCurl"),
    ("MR-Curl", "MiddleRingCurl"),
    ("IM-High-Curl", "IndexMiddleHighCurl"),
    ("MR-High-Curl", "MiddleRingHighCurl"),
):
    register_manager_based_rl_env(
        task_id=f"Velocity-Biped-{pair}-WujiHand2",
        env_cfg_module=f"{__name__}.biped_env_cfg",
        env_cfg_name=f"WujiHand2{variant}EnvCfg",
        agent_cfg_entry_points={
            "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2{variant}PPORunnerCfg",
        },
    )
