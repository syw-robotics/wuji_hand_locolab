# Copyright (c) 2026 Holiday Robotics
# Adapted from wuji-isaaclab-exp (e9c8a59). See licenses/wuji-isaaclab-exp/LICENSE.
# SPDX-License-Identifier: MIT

"""WH120 firmware drives and five-finger stance of the free right hand."""

from isaaclab.actuators import ImplicitActuatorCfg

from .hand2_common import HAND2_JOINT_SDK_NAMES

# WH120 drive parameters and stance angles in SDK order.
# fmt: off
# joint: (stiffness, damping, effort, friction, armature, no-load speed [rad/s], stance [rad])
_FREE_DRIVE = {
    "r_thumb_cmc_flex":         (2.71811172, 0.0710373541, 0.948, 0.0421002113, 0.0001457162, 8.587, 0.9811),
    "r_thumb_cmc_abd":          (2.03284938, 0.0517143721, 0.709, 0.0342266392, 0.0001366389, 11.1, -1.1703),
    "r_thumb_mcp":              (1.2707459, 0.0225926698, 0.4432, 0.0187921182, 0.0001273553, 12.86, 0.5856),
    "r_thumb_ip":               (0.762103476, 0.0132149052, 0.2658, 0.0122545518, 8.768902e-05, 13.5, 0.1003),
    "r_index_finger_mcp_flex":  (2.71811172, 0.0691573841, 0.948, 0.0432152175, 0.0001130474, 8.203, 0.3089),
    "r_index_finger_mcp_abd":   (0.95936728, 0.0223852366, 0.3346, 0.0177932607, 5.127161e-05, 8.11, -0.2527),
    "r_index_finger_pip":       (0.95936728, 0.0170197359, 0.3346, 0.0297927367, 4.843783e-05, 12.86, 0.4278),
    "r_index_finger_dip":       (0.95936728, 0.0160558073, 0.3346, 0.0161822467, 7.906193e-05, 13.5, 0.3572),
    "r_middle_finger_mcp_flex": (2.71811172, 0.070426818, 0.948, 0.0407581369, 0.0002011048, 8.203, 0.3324),
    "r_middle_finger_mcp_abd":  (0.95936728, 0.0232695225, 0.3346, 0.0240616629, 7.106655e-05, 8.11, -0.214),
    "r_middle_finger_pip":      (0.95936728, 0.0172505037, 0.3346, 0.0127755677, 6.054746e-05, 12.86, 0.2333),
    "r_middle_finger_dip":      (0.95936728, 0.016102304, 0.3346, 0.01091698, 5.659272e-05, 13.5, 0.4361),
    "r_ring_finger_mcp_flex":   (2.71811172, 0.0696152959, 0.948, 0.0605401788, 0.0001393897, 8.203, 0.2091),
    "r_ring_finger_mcp_abd":    (0.95936728, 0.0223852366, 0.3346, 0.0266927477, 3.544108e-05, 8.11, -0.1866),
    "r_ring_finger_pip":        (0.95936728, 0.0167044184, 0.3346, 0.0148677454, 5.233974e-05, 12.86, 0.539),
    "r_ring_finger_dip":        (0.95936728, 0.0159894547, 0.3346, 0.0215947297, 6.047948e-05, 13.5, 0.4414),
    "r_pinky_mcp_flex":         (2.5581216, 0.0639530425, 0.8922, 0.0338251954, 9.706259e-05, 8.203, 0.2853),
    "r_pinky_mcp_abd":          (0.63938704, 0.014919031, 0.223, 0.0261331247, 3.826054e-05, 8.11, 0.3934),
    "r_pinky_pip":              (0.63938704, 0.0122811004, 0.223, 0.0142008972, 4.664456e-05, 12.86, 0.849),
    "r_pinky_dip":              (0.63938704, 0.0106564507, 0.223, 0.0129471168, 4.743778e-05, 13.5, 0.1),
}
# fmt: on

if list(_FREE_DRIVE) != HAND2_JOINT_SDK_NAMES:
    raise ValueError("WH120 drives must match the native Hand2 SDK order.")
JOINT_NAMES = HAND2_JOINT_SDK_NAMES

NO_LOAD_SPEED = {name: drive[5] for name, drive in _FREE_DRIVE.items()}

STANCE_HEIGHT = 0.132
STANCE_JOINT_POS = {name: drive[6] for name, drive in _FREE_DRIVE.items()}

FREE_HAND_ACTUATORS = {
    "fingers": ImplicitActuatorCfg(
        joint_names_expr=JOINT_NAMES,
        stiffness={name: drive[0] for name, drive in _FREE_DRIVE.items()},
        damping={name: drive[1] for name, drive in _FREE_DRIVE.items()},
        joint_effort_limit={name: drive[2] for name, drive in _FREE_DRIVE.items()},
        friction={name: drive[3] for name, drive in _FREE_DRIVE.items()},
        armature={name: drive[4] for name, drive in _FREE_DRIVE.items()},
    )
}
