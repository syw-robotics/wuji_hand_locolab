# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Register Wuji Hand 2 manipulation and locomotion tasks."""

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##

# Defer MDP terms and assetx exports until a task is selected.
_BLACKLIST_PKGS = ["utils", ".mdp", ".mdp_cfg"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)
