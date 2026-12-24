# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Register the Wuji Hand 2 roll and recovery tasks, each with its ``-Play`` counterpart."""

from locolab.utils.gym_registration import register_manager_based_rl_env

from . import agents

register_manager_based_rl_env(
    task_id="Flip-Forward-WujiHand2",
    env_cfg_module=f"{__name__}.flat_env_cfg",
    env_cfg_name="WujiHand2FlipEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2FlipPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="Flip-Side-WujiHand2",
    env_cfg_module=f"{__name__}.flat_env_cfg",
    env_cfg_name="WujiHand2SideFlipEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2SideFlipPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="Recovery-Side-WujiHand2",
    env_cfg_module=f"{__name__}.recovery_env_cfg",
    env_cfg_name="WujiHand2SideRecoveryEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{agents.__name__}.z_rl_ppo_cfg:WujiHand2SideRecoveryPPORunnerCfg",
    },
)
