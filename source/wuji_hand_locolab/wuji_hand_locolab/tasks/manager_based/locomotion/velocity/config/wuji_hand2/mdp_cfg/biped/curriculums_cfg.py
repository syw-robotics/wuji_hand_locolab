# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from .....mdp.curriculums import reduce_free_motion


@configclass
class CurlCurriculumCfg:
    """Reduce action scales on the three unused digits as a policy learns to keep them curled."""

    free_motion = CurriculumTermCfg(func=reduce_free_motion, params={"steps": 0})
