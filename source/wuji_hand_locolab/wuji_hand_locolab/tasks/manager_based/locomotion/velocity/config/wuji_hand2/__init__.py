# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Register the Wuji Hand 2 walking tasks."""

from locolab.utils.gym_registration import register_manager_based_rl_env

from . import agents

register_manager_based_rl_env(
    task_id="Velocity-Omni-WujiHand2",
    env_cfg_module=f"{__name__}.flat_env_cfg",
    env_cfg_name="WujiHand2OmniEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2OmniPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="Velocity-Biped-WujiHand2",
    env_cfg_module=f"{__name__}.biped_env_cfg",
    env_cfg_name="WujiHand2BipedPresets",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2BipedPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="Push-Cube-WujiHand2",
    env_cfg_module=f"{__name__}.push_env_cfg",
    env_cfg_name="WujiHand2PushEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2PushPPORunnerCfg",
    },
)
