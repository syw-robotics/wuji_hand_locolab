# Copyright (c) 2026, The Loco Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Wuji Hand 2 locomotion conventions shared by the tasks and offline rollout tools."""

# Start and signed excursion of each balance target. Dip and wave use metres, sway uses unit gravity.
BALANCE_TARGETS = {"dip": (0.14, -0.065), "sway": (0.0, 0.50), "wave": (0.006, 0.085)}

# Indices into the five digits in SDK order, with the thumb at index zero.
FINGER_PAIRS = {"IM": (1, 2), "MR": (2, 3)}

# Ground load thresholds [N] and the command tolerance for switching to standing.
TIP_CONTACT_N = 0.05
TIP_SUPPORT_N = 0.2
STANDING_EPS = 1.0e-5

# The turn and settling windows are shared by training, playback and scoring.
FLIP_START_S = 0.5
FLIP_S = 1.0
FLIP_END_S = FLIP_START_S + FLIP_S
LAND_S = FLIP_END_S + 0.3
