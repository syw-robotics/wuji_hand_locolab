# Copyright (c) 2026, Wuji Technology Co., Ltd.
# Adapted from wuji-mjlab (https://github.com/wuji-technology/wuji-mjlab).
# Original code is licensed under Apache-2.0; see licenses/wuji-mjlab/.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Physics presets for Wuji Hand 2 manipulation and locomotion."""

from isaaclab.utils import configclass

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg

from isaaclab_tasks.utils import PresetCfg


@configclass
class ManipulationPhysicsCfg(PresetCfg):
    """Selectable physics backends for the in-hand manipulation tasks.

    Only Newton MJWarp is offered. The assets carry MuJoCo contact parameters, and the PhysX
    backends do not recognize the fixed hand base that assetx exports.
    """

    # newton mjwarp. Cone, impratio, integrator and tolerance follow the mjlab reference task.
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=400,  # Number of constraints per environment (world)
            nconmax=96,  # Number of contact points per environment (world)
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            # Solves need 4 iterations on average and 8 for 99.9% of steps. The solver prints a warning for every
            # solve or line search it cuts short, so both limits leave room.
            iterations=20,
            ls_iterations=50,
            tolerance=1e-8,
            # The hand and the object are convex, so MuJoCo's own collision detection applies.
            use_mujoco_contacts=True,
        ),
        num_substeps=1,
    )

    default = newton_mjwarp


# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# Original code is licensed under MIT.


@configclass
class LocomotionPhysicsCfg(PresetCfg):
    """Configure the Newton MJWarp solver for a free hand on flat ground."""

    # Preserve the WH120 training preset for ground contact. The free hand has no
    # grasped object, and the stance and roll policies share the same solver budget.
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            iterations=10,
            ls_iterations=20,
            tolerance=1.0e-8,
            impratio=2.0,
            cone="pyramidal",
            njmax=512,
            nconmax=64,
            use_mujoco_contacts=True,
        ),
        default_shape_cfg=NewtonShapeCfg(gap=0.0),
        num_substeps=1,
    )
    default = newton_mjwarp
