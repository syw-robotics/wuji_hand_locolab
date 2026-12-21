# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Wuji cube reorientation geometry shared by Studio and Viser."""

import mujoco
import torch

from locolab.utils.viewer.assets import robot_mjcf_path


def extend_reorient_viewer(env, spec):
    """Record both cube poses so the target layer can also be toggled in replay."""
    # Let mjviser place the fixed mount and wrist from each environment's poses.
    spec.body("r_mount").add_freejoint()
    command = env.command_manager.get_term("object_pose")
    cube = mujoco.MjSpec.from_file(str(robot_mjcf_path(command.object.cfg)))
    goal = cube.copy()
    spec.attach(cube, prefix="view_", frame=spec.worldbody.add_frame())
    goal.delete(goal.geom("cube_collision"))
    spec.attach(goal, prefix="debug/target_", frame=spec.worldbody.add_frame())
    goal_pos = command.pos_command_w + command.pos_command_w.new_tensor(command.cfg.marker_pos_offset)

    def extra_poses(selector):
        cube_pose = command.object.data.root_pose_w.torch[selector]
        goal_pose = torch.cat((goal_pos[selector], command.quat_command_w[selector]), dim=-1)
        return torch.stack((cube_pose, goal_pose), dim=1)

    return extra_poses
