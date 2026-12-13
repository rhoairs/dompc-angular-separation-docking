"""Planar signed SAT separation, in metres, for sampled convex footprints."""

import numpy as np

from common import AUDIT_DT, VEHICLE


def sample_times(times, dt=AUDIT_DT):
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Require at least two increasing timestamps")
    count = round((times[-1] - times[0]) / dt)
    return np.linspace(times[0], times[-1], count + 1)


def nominal_footprints(poses):
    front, rear, half = VEHICLE["lf"], VEHICLE["lb"], VEHICLE["width"] / 2
    corners = np.array([[-rear, -half], [front, -half], [front, half], [-rear, half]])
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    axes = np.stack((np.c_[c, s], np.c_[-s, c]), axis=1)
    return poses[:, None, :2] + np.einsum("vi,nij->nvj", corners, axes), axes


def box_footprints(translation, angles_radians, local_corners):
    """Rotate all 8 box corners using CARLA pitch/yaw/roll convention."""
    pitch, yaw, roll = angles_radians.T
    cp, cy, cr = np.cos(pitch), np.cos(yaw), np.cos(roll)
    sp, sy, sr = np.sin(pitch), np.sin(yaw), np.sin(roll)
    axes = np.stack((
        np.c_[cp * cy, cp * sy, sp],
        np.c_[cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, -cp * sr],
        np.c_[-cy * sp * cr - sy * sr, -sy * sp * cr + cy * sr, cp * cr],
    ), axis=1)
    vertices = translation[:, None, :2] + np.einsum("vi,nij->nvj", local_corners, axes[:, :, :2])
    return vertices, axes


def box_horizontal_normals(actor_axes, box_axes):
    projected = np.einsum("vi,nij->nvj", box_axes, actor_axes[:, :, :2])
    return projected[:, :, ::-1] * [-1, 1]


def rectangle(center, length, width, yaw):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, width / 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return corners @ np.array([[c, s], [-s, c]]) + center


def audit_sat(times, vertices, axes, shapes):
    """Return the nearest separating-axis gap, with ID and time. Touch counts as contact."""
    if not shapes:
        return {"min_sat_m": None, "contact_samples": 0, "closest_time_s": None,
                "closest_object": None, "first_contact_s": None, "contact_objects": [],
                "per_object_min_sat_m": {}}

    obstacles = np.asarray([shape["vertices"] for shape in shapes])
    edges = obstacles[:, 1:3] - obstacles[:, :2]
    normals = edges[:, :, ::-1] * [-1, 1]
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    static_proj = np.einsum("mki,mvi->mkv", normals, obstacles)
    static_min, static_max = static_proj.min(axis=-1), static_proj.max(axis=-1)
    limits = np.stack((obstacles.min(axis=1), obstacles.max(axis=1)), axis=1)
    best_gap = np.inf
    best_frame = best_shape = None
    first_contact = None
    contact_samples = 0
    per_object = np.full(len(shapes), np.inf)
    for start in range(0, len(times), 256):
        car = vertices[start:start + 256]
        car_axes = axes[start:start + 256]
        norms = np.linalg.norm(car_axes, axis=-1, keepdims=True)
        car_axes = np.divide(car_axes, norms, out=np.zeros_like(car_axes), where=norms > 1e-9)
        car_min, car_max = car.min(axis=(0, 1)), car.max(axis=(0, 1))
        aabb_gap = np.maximum(car_min - limits[:, 1], limits[:, 0] - car_max).max(axis=1)
        # A support-axis gap for two polygons is at least their Euclidean
        # separation divided by sqrt(2) for these rectangular obstacles.
        # Use this bound only to omit boxes already proven unable to beat
        # their own running minimum. A missing minimum keeps the box eligible.
        selected = np.flatnonzero(aabb_gap <= np.maximum(0., per_object) * np.sqrt(2) + 1e-9)
        closest = np.full(len(car), np.inf)
        for chunk_start in range(0, len(selected), 96):
            ids = selected[chunk_start:chunk_start + 96]
            p = np.einsum("mki,nvi->nmkv", normals[ids], car)
            static_gap = np.maximum(static_min[ids] - p.max(axis=-1),
                                    p.min(axis=-1) - static_max[ids]).max(axis=-1)
            on_car = np.einsum("nki,nvi->nkv", car_axes, car)
            other = np.einsum("nki,mvi->nmkv", car_axes, obstacles[ids])
            moving_gap = np.maximum(other.min(axis=-1) - on_car.max(axis=-1)[:, None],
                                    on_car.min(axis=-1)[:, None] - other.max(axis=-1))
            moving_gap = np.where(norms[:, None, :, 0] > 1e-9, moving_gap, -np.inf)
            gap = np.maximum(static_gap, moving_gap.max(axis=-1))
            per_object[ids] = np.minimum(per_object[ids], gap.min(axis=0))
            closest = np.minimum(closest, gap.min(axis=1))
            row, col = np.unravel_index(gap.argmin(), gap.shape)
            if gap[row, col] < best_gap:
                best_gap, best_frame, best_shape = gap[row, col], start + row, ids[col]
        contact = np.flatnonzero(closest <= 1e-8)
        contact_samples += len(contact)
        if contact.size and first_contact is None:
            first_contact = float(times[start + contact[0]])
    return dict(min_sat_m=float(best_gap), contact_samples=contact_samples,
                closest_time_s=float(times[best_frame]), closest_object=shapes[best_shape]["id"],
                first_contact_s=first_contact,
                contact_objects=[shapes[i]["id"] for i in np.flatnonzero(per_object <= 1e-8)],
                per_object_min_sat_m={shape["id"]: float(g) for shape, g in zip(shapes, per_object)})


def interpolated_poses(times, poses, sample):
    angles = np.unwrap(poses[:, 2])
    return np.column_stack([np.interp(sample, times, v) for v in (*poses[:, :2].T, angles)])
