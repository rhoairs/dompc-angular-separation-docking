"""Read-only adapters for the frozen route B and baseline controllers."""
import inspect
import sys
import types

import numpy as np

from common import BASE, FROZEN, HERE

sys.path.insert(0, str(FROZEN))
import run_obca as original

sys.path.insert(0, str(BASE))
import runner as static

LEVELS = {'Clean': (0., 0.), 'Level-1': (.01, .5), 'Level-2': (.03, 1.5), 'Level-3': (.05, 2.5)}
SEEDS = (10517, 20639, 30873)


class GoalObservation:
    """10 Hz updates and zero-order hold, with independent AR(1) components."""
    def __init__(self, goal, level, seed):
        self.truth = np.asarray(goal)
        self.base = np.array([*([LEVELS[level][0]]*2), np.deg2rad(LEVELS[level][1])])
        self.rng = np.random.default_rng(seed)
        self.error = np.zeros(3)
        self.records = []

    def frame(self, tick, pose, target):
        if tick % 10:
            return False
        distance = float(np.linalg.norm(pose[:2]-self.truth[:2]))
        active = distance <= 8.
        if active:
            scale = .5+.5*min(distance, 8.)/5.
            self.error = .7*self.error+np.sqrt(1.-.7**2)*self.rng.normal(size=3)*self.base*scale
        else:
            scale = 0.
            self.error.fill(0.)
        changed = not np.array_equal(target, self.truth+self.error)
        target[:] = self.truth+self.error
        self.records.append([tick, distance, int(active), scale, *self.error, *target])
        return changed


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Frozen instrumentation anchor mismatch: {old[:140]}')
    return source.replace(old, new)


def route_b(observation=None):
    source = inspect.getsource(original.run)
    source = replace_once(source, "    bench.native.EXP=HERE/'build'/'obca_angle_trust_qp1'",
                                  "    bench.native.EXP=LOCAL_BUILD/'angular'")
    if observation is not None:
        source = replace_once(source, "    recovery=Recovery(collision,goal,aisle)",
                                      "    sensed_goal=goal.copy()\n    recovery=Recovery(collision,sensed_goal,aisle)")
        source = replace_once(source, '        pose=plant.x0.copy()',
            '''        pose=plant.x0.copy()
        if OBSERVATION.frame(tick, pose, sensed_goal):
            planner.separators.goal=sensed_goal
            planner.separators.goal_axis=planner.separators.seed(sensed_goal[None])[0]''')
        source = replace_once(source, '        planner.plan(path,goal,False', '        planner.plan(path,sensed_goal,False')
        source = replace_once(source,'bench.goal_errors(self.x0_dead_time,goal)',
                                     'bench.goal_errors(self.x0_dead_time,sensed_goal)')
        source = replace_once(source, '        previous_done=done',
            '''        sense_x,sense_y,sense_yaw=bench.goal_errors(pose,sensed_goal)
        sensed_done=abs(sense_x)<.05 and abs(sense_y)<.05 and abs(sense_yaw)<np.deg2rad(2.) and abs(pose[3])<.05
        previous_done=sensed_done''')
        source = replace_once(source, 'path.ego_data.segment_end_idx==len(path.x),done)',
                                      'path.ego_data.segment_end_idx==len(path.x),sensed_done)')
    scope = dict(vars(original), LOCAL_BUILD=HERE/'build', OBSERVATION=observation)
    exec(compile(source, str(FROZEN/'run_obca.py'), 'exec'), scope)
    return scope['run']


def run_baseline(case, arm, out):
    return static.run(case, arm, out)
