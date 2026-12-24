# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""Newton preset for a single free hand on a plane."""

from isaaclab.utils import configclass

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg

from isaaclab_tasks.utils import PresetCfg


@configclass
class HandPhysicsCfg(PresetCfg):
    """Configure the Newton MJWarp solver for a free hand on flat ground."""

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
