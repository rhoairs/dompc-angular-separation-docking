"""Select Cartesian half-planes from the current nominal poses and map geometry."""
import numpy as np

from experiment import bench
from layout import official_boundaries


def obstacle_schedule(case):
    from schedule import supports

    box = np.asarray(case["verts"], dtype=float)

    def select(poses, planner):
        planes, _ = supports(box, poses[:, :3])
        return planes

    return select


def aisle_schedule(_):
    from aisle import COUNT, MARGIN

    blocks = [edge[i:min(i+8, len(edge))] for edge in official_boundaries()
              for i in range(500, len(edge)-1, 7)]
    starts = np.stack([b[0] for b in blocks])
    directions = np.stack([b[-1]-b[0] for b in blocks])
    lengths_squared = np.sum(directions**2, axis=-1)
    points = np.stack([np.pad(b, ((0, 8-len(b)), (0, 0)), mode="edge") for b in blocks])
    tangents = np.diff(points, axis=1)
    normals = np.stack((tangents[..., 1], -tangents[..., 0]), axis=-1)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths>0)

    def select(poses, planner):
        planes = np.zeros((len(poses), COUNT, 3))
        planes[:, :, 2] = 1.
        if planner.path.is_segment_forward():
            return planes
        active = np.linalg.norm(poses[:, :2]-planner.goal_state[:2], axis=1) <= 14
        if not active.any():
            return planes

        q = poses[active]
        center = q[:, :2] + ((bench.FRONT-bench.REAR)/2) * np.column_stack((np.cos(q[:, 2]), np.sin(q[:, 2])))
        r = center[:, None, :] - starts
        projection = np.clip(np.einsum("nbi,bi->nb", r, directions)/lengths_squared, 0, 1)
        nearest = np.argsort(np.sum((r-projection[..., None]*directions)**2, axis=-1), axis=1)[:, :COUNT]
        vertices = points[nearest]
        wall_axes = normals[nearest]
        c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
        body_axes = np.stack((np.column_stack((c,s)), np.column_stack((-s,c))), axis=1)
        body_axes = np.broadcast_to(body_axes[:, None, :, :], (*wall_axes.shape[:2], 2, 2))
        axes = np.concatenate((wall_axes, -wall_axes, body_axes, -body_axes), axis=2)
        b = np.einsum("nbpi,nbai->nbpa", vertices, axes).min(axis=2)
        clearance = b - np.einsum("nci,nbai->nbca", bench.corners(q), axes).max(axis=2)
        clearance[np.all(axes == 0, axis=-1)] = -np.inf
        best = clearance.argmax(axis=2)
        axis = np.take_along_axis(axes, best[..., None, None], axis=2).squeeze(axis=2)
        offset = np.take_along_axis(b, best[..., None], axis=2).squeeze(axis=2) - MARGIN
        planes[active] = np.concatenate((axis, offset[..., None]), axis=2)
        return planes

    return select
