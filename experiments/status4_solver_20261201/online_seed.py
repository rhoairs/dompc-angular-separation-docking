"""Generate a map-only geometric initial guess for the reverse docking pass."""
from math import comb
from time import perf_counter_ns

import numpy as np

from layout import Obstacles, boundary_gap


def bernstein(degree, t):
    return np.column_stack([comb(degree, k)*t**k*(1-t)**(degree-k) for k in range(degree+1)])


class GeometricSeed:
    def __init__(self, box):
        self.obstacle = Obstacles([box])
        self.t = np.linspace(0, 1, 105)
        self.bases = [bernstein(d, self.t) for d in (5, 4, 3)]
        self.last_attempt = -np.inf
        self.successes = []
        self.attempts = []
        self.ratios = np.array([.42, .65, .85, 1.05, 1.25])

    def curves(self, start, goal, wheelbase, steer_limit):
        chord = goal[:2] - start[:2]
        length = np.linalg.norm(chord)
        direction = chord / length
        lateral = np.array([-direction[1], direction[0]])
        d0 = -np.array([np.cos(start[2]), np.sin(start[2])])
        d1 = -np.array([np.cos(goal[2]), np.sin(goal[2])])
        normal = np.array([-d0[1], d0[0]])
        r0, r1, offsets = np.meshgrid(self.ratios, self.ratios, [0., .2, .4, .6, .8, 1., -.2, -.4], indexing="ij")
        v0 = r0.ravel()[:, None]*length*d0
        v1 = r1.ravel()[:, None]*length*d1
        a0 = -np.tan(start[4])/wheelbase * (r0.ravel()[:, None]*length)**2 * normal
        controls = np.empty((len(v0), 6, 2))
        controls[:, 0] = start[:2]
        controls[:, 1] = start[:2] + v0/5
        controls[:, 2] = 2*controls[:, 1] - controls[:, 0] + a0/20
        controls[:, 5] = goal[:2]
        controls[:, 4] = goal[:2] - v1/5
        controls[:, 3] = 2*controls[:, 4] - controls[:, 5]
        t = self.t
        bump = 64*t**3*(1-t)**3
        bump_d = 192*t**2*(1-t)**2*(1-2*t)
        bump_dd = 384*t*(1-t)*((1-2*t)**2-t*(1-t))
        side = offsets.ravel()[:, None, None]*lateral[None, None, :]
        xy = self.bases[0] @ controls + bump[None, :, None]*side
        dp = self.bases[1] @ (5*np.diff(controls, axis=1)) + bump_d[None, :, None]*side
        ddp = self.bases[2] @ (20*np.diff(controls, n=2, axis=1)) + bump_dd[None, :, None]*side
        speed = np.linalg.norm(dp, axis=-1)
        monotone = np.min(dp @ direction, axis=1) > .15
        curvature = (dp[..., 0]*ddp[..., 1] - dp[..., 1]*ddp[..., 0])/np.maximum(speed, 1e-6)**3
        eligible = monotone & (np.max(np.abs(curvature), axis=1) <= np.tan(steer_limit)/wheelbase + 1e-8)
        if not eligible.any():
            return None

        yaw = np.unwrap(np.arctan2(dp[eligible, :, 1], dp[eligible, :, 0]) + np.pi, axis=1)
        yaw += (2*np.pi*np.round((start[2]-yaw[:, 0])/(2*np.pi)))[:, None]
        poses = np.concatenate((xy[eligible], yaw[..., None]), axis=-1)
        gaps = self.obstacle.gaps(poses.reshape(-1, 3)).reshape(len(poses), -1)
        length = np.linalg.norm(np.diff(poses[:, :, :2], axis=1), axis=-1).sum(axis=1)
        ranked = np.argsort(length + 1.5*np.max(np.abs(curvature[eligible]), axis=1))
        for i in ranked[gaps[ranked].min(axis=1) >= .10]:
            if boundary_gap(poses[i], np.ones(len(t), dtype=bool)).min() >= .06:
                return poses[i], -np.arctan(wheelbase*curvature[eligible][i]), float(gaps[i].min())
        return None

    def __call__(self, planner):
        if planner.path.is_segment_forward() or self.successes:
            return None
        t = planner.t_ros4vis
        start = planner.x0_dead_time.copy()
        goal = planner.goal_state
        if not 4 <= np.linalg.norm(goal[:2]-start[:2]) <= 10.5 or t-self.last_attempt < .25:
            return None
        self.last_attempt = t
        began = perf_counter_ns()
        curve = self.curves(start, goal, planner.params.vehicle.wb, planner.params.vehicle.delta_max)
        elapsed_ms = (perf_counter_ns()-began)*1e-6
        self.attempts.append(dict(time_s=t, elapsed_ms=elapsed_ms, available=curve is not None))
        if curve is None:
            return None
        poses, steering, gap = curve
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
        dx = np.zeros(planner.N+1)
        speed = np.zeros(planner.N+1)
        speed[0] = max(0., -start[3])
        dt = planner.Tf / planner.N
        for k in range(planner.N):
            dx[k+1] = min(dx[k]+dt*speed[k], arc[-1])
            target = min(1.0, np.sqrt(1.6*(arc[-1]-dx[k+1])))
            speed[k+1] = np.clip(target, speed[k]-.1, speed[k]+.1)
        geometry = np.column_stack([np.interp(dx, arc, row) for row in poses.T])
        progress = np.minimum(start[5]+dx, planner.references.theta_f+planner.res)
        x = np.column_stack((geometry, -speed, np.interp(dx, arc, steering), progress))
        x[0] = start
        u = np.clip(np.diff(x[:, 3:], axis=0)/dt, [-5., -1., 0.], [5., 1., 10.])
        self.successes.append(dict(time_s=t, elapsed_ms=elapsed_ms, minimum_seed_sat_m=gap, seed_length_m=float(arc[-1])))
        return x, u, geometry
