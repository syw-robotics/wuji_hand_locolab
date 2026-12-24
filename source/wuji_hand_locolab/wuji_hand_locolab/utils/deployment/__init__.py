# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Choose the deployment format after the Z-RL actor has been exported."""

from pathlib import Path


def export_reorient_deployment(env, path: str | Path, clip_actions: float | None = None) -> None:
    """Keep the play script's callback and apply the wuji-mjlab conversion only to the cube task."""
    from wuji_hand_locolab.tasks.manager_based.locomotion.velocity.config.wuji_hand2.base_env_cfg import HandBaseEnvCfg

    if isinstance(env.cfg, HandBaseEnvCfg):
        from locolab.utils.deployment import export_deployment
    else:
        from .reorient import export_reorient_deployment as export_deployment

    export_deployment(env, path, clip_actions)
