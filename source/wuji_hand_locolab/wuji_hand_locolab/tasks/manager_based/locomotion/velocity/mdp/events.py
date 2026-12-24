# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Newton contact and actuator randomization for the floating hand, and settings of its MJWarp solver."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from newton import ModelFlags, ShapeFlags

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import sample_log_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


def configure_hand_solver(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Use joint force limits for motor torque across all worlds in a single-hand scene."""
    # Only the joint limit should restrict motor torque, including the speed envelope.
    env.sim.backend_manager.backend.solver.mjw_model.actuator_forcelimited.zero_()
    configure_solver_warnings(env)


def configure_solver_warnings(env: ManagerBasedRLEnv) -> None:
    """Suppress iteration-limit flags on MJWarp versions that can filter individual warnings."""
    from mujoco_warp import OverflowType

    model = env.sim.backend_manager.backend.solver.mjw_model
    # Keep capacity and invalid-state warnings. A boolean switch cannot filter individual flags.
    if not isinstance(model.opt.warn_overflow, bool):
        model.opt.warn_overflow &= ~int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)


class RandomizeHandContact(ManagerTermBase):
    """Randomize the friction and contact stiffness of the hand's colliders.

    All ranges are sampled log-uniformly, so their bounds must be positive. Each collider in each environment draws
    its own sliding friction coefficient from ``friction_range`` and its own factor on torsional friction. All
    colliders of an environment share one stiffness factor, and damping scales with its square root to keep the
    damping ratio. Factors apply to the values found at construction, so repeated events do not compound.

    ``asset_cfg`` only names the asset. A body selection in it has no effect.

    Raises:
        ValueError: If a collider's solref is not in the direct form (-stiffness, -damping).
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        asset = env.scene[cfg.params["asset_cfg"].name]
        model = env.sim.backend_manager.backend.model
        view = asset.root_view
        self._mu = wp.to_torch(view.get_attribute("shape_material_mu", model)[:, 0])
        self._torsional = wp.to_torch(view.get_attribute("shape_material_mu_torsional", model)[:, 0])
        self._solref = wp.to_torch(view.get_attribute("mujoco.solref", model)[:, 0])
        flags = wp.to_torch(view.get_attribute("shape_flags", model)[:, 0])[0]
        self._shapes = ((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0).nonzero(as_tuple=True)[0]
        self._default_torsional = self._torsional[:, self._shapes].clone()
        self._default_solref = self._solref[:, self._shapes].clone()
        if (self._default_solref > 0).any():
            raise ValueError("RandomizeHandContact needs direct solref (-stiffness, -damping) on every shape")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        friction_range: tuple[float, float],
        torsional_scale_range: tuple[float, float],
        stiffness_scale_range: tuple[float, float],
    ) -> None:
        """Sample per-collider friction and per-hand stiffness for the selected environments."""
        env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        rows, shapes = env_ids[:, None], self._shapes[None, :]
        shape = (len(env_ids), len(self._shapes))
        self._mu[rows, shapes] = sample_log_uniform(*friction_range, shape, env.device)
        torsional = self._default_torsional[env_ids] * sample_log_uniform(*torsional_scale_range, shape, env.device)
        self._torsional[rows, shapes] = torsional
        scale = sample_log_uniform(*stiffness_scale_range, (len(env_ids), 1), env.device)
        solref = self._default_solref[env_ids].clone()
        solref[..., 0] *= scale
        solref[..., 1] *= scale.sqrt()
        self._solref[rows, shapes] = solref
        env.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def randomize_effort_limits(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    scale_range: tuple[float, float],
) -> None:
    """Scale the effort limit of each selected joint by its own uniform random factor.

    Factors apply to the current limits, so repeated events compound. Use this term at startup only.
    """
    env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
    asset = env.scene[asset_cfg.name]
    joint_ids = torch.arange(asset.num_joints, device=env.device)[asset_cfg.joint_ids]
    default = asset.data.joint_effort_limits.torch[env_ids][:, joint_ids]
    scale = torch.empty_like(default).uniform_(*scale_range)
    asset.write_joint_effort_limit_to_sim_index(limits=default * scale, joint_ids=joint_ids, env_ids=env_ids)
