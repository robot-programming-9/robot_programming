"""Numerical visualization helpers; never generate or change joint commands."""
import numpy as np
from .core import normal_toward_camera, transform


def ideal_camera_pose(T_BM, T_BC, distance):
    """Unconstrained optical pose: standoff along marker normal, looking at marker.

    Prefer upright optical orientation (base +Z up). Roll is illustrative,
    not a controlled task. The target may be outside the 2R workspace.
    """
    n = normal_toward_camera(T_BM, T_BC[:3, 3])
    z = -n
    x = np.cross(z, [0., 0., 1.])
    if np.linalg.norm(x) < 1e-8:
        # For vertical sightlines use the marker x axis (orthogonal to normal).
        x = T_BM[:3, 0].copy()
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return transform(np.column_stack((x, y, z)), T_BM[:3, 3] + distance*n)


def camera_poses(model, q, cmd, T_CM, distance):
    """Current, ideal target (controller input), and command-predicted optical poses."""
    current = model.fk(q)
    target = ideal_camera_pose(current @ T_CM, current, distance)
    commanded = model.fk(cmd)
    return current, target, commanded
