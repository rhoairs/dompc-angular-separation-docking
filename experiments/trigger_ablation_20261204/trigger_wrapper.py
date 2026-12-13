"""Thread-local launch wrapper. Frozen modules and run functions keep their original bytes."""

import inspect
import sys

import numpy as np

from ablation_io import FROZEN, HERE

sys.path.insert(0, str(FROZEN))
import run_obca as original


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Frozen adapter anchor mismatch: {old!r}")
    return source.replace(old, new)


class NoSearch(original.Recovery):
    def warm_kernel(self):
        # Includes the dummy initial kernel invocation in the zero-search guarantee.
        return None

    def update(self, cp, pose, prediction, sat, tick, final, done):
        return None


class Reactive(original.Recovery):
    def __init__(self, collision, goal, aisle):
        super().__init__(collision, goal, aisle)
        self.failure_ticks = 0
        self.observations = []

    def observe(self, cp, pose, prediction, sat, tick, final, done, real_stall, repeated_failure):
        dx, dy, yaw = original.bench.goal_errors(prediction[-1], self.goal)
        forecast = ((np.hypot(dx, dy) > .30 or abs(yaw) > np.deg2rad(5.))
                    and np.max(abs(prediction[-10:, 3])) < .05)
        eligible_risk = (self.window_open and (final or self.route is not None)
                         and not done and self.locked_at is None)
        self.observations.append(dict(
            tick=tick, final_segment=bool(final), path_id=int(cp.path.path_id),
            planned_gear=1 if cp.path.is_segment_forward() else -1,
            window_open=bool(self.window_open), approach_locked=self.locked_at is not None,
            real_stall=bool(real_stall), failure_streak=self.failure_ticks,
            consecutive_solver_failure=bool(repeated_failure),
            predicted_clearance=bool(sat.min() < original.WARNING),
            predicted_stagnation=bool(final and forecast),
            predictive_risk_without_cooldown_and_slot=bool(eligible_risk and
                                                         (sat.min() < original.WARNING or forecast))))


def reactive_update():
    source = inspect.getsource(original.Recovery.update)
    source = "\n".join(line[4:] for line in source.splitlines())
    guard = "    if (done or self.locked_at"
    source = replace_once(source, guard, """    self.failure_ticks = self.failure_ticks + 1 if cp.status != 0 else 0
    repeated_failure = self.failure_ticks >= 3
    passive = real_stall or repeated_failure
    self.observe(cp, pose, prediction, sat, tick, final, done, real_stall, repeated_failure)
    if (done or self.locked_at""")
    begin = source.index("    dx,dy,yaw=bench.goal_errors")
    end = source.index("    state=cp.x0_dead_time.copy()", begin)
    source = source[:begin] + """    if passive and not self.accepts['avoidance'] and self.requests['avoidance'] < 3:
        slot='avoidance'
    elif passive and not self.accepts['recovery'] and self.requests['recovery'] < 3:
        slot='recovery'
    else:
        return
    reasons=[]
    if real_stall:
        reasons.append('actual_stagnation')
    if repeated_failure:
        reasons.append('three_or_more_consecutive_nonzero_status')
""" + source[end:]
    source = replace_once(source, "    self.events.append(event)", """    event['actual_clearance_m'] = float(self.collision.box_distance(pose[None, :3])[0])
    event['delayed_seed_clearance_m'] = float(self.collision.box_distance(state[None, :3])[0])
    event['nonzero_status_streak'] = self.failure_ticks
    self.events.append(event)""")
    scope = dict(vars(original))
    exec(compile(source, "<Reactive-Stitch guarded trigger adapter>", "exec"), scope)
    return scope["update"]


Reactive.update = reactive_update()


def runner(arm="Full Proposed"):
    source = inspect.getsource(original.run)
    source = replace_once(source, "    bench.native.EXP=HERE/'build'/'obca_angle_trust_qp1'",
                          "    bench.native.EXP=LOCAL_BUILD")
    recovery_class = original.Recovery
    if arm != "Full Proposed":
        recovery_class = {"No-Search": NoSearch, "Reactive-Stitch": Reactive}[arm]
        source = replace_once(source, "    print(case['id'],'settled'",
                              """    save_diagnostics(recovery, folder, result, ARM)
    print(case['id'],'settled'""")
    scope = dict(vars(original), LOCAL_BUILD=HERE / "build" / "angular", Recovery=recovery_class,
                 save_diagnostics=save_diagnostics, ARM=arm)
    exec(compile(source, original.__file__, "exec"), scope)
    return scope["run"]


def save_diagnostics(recovery, folder, result, arm):
    from ablation_io import write
    assert len(result["events"]) <= 6 and len(result["injections"]) <= 2
    if arm == "No-Search":
        assert not result["events"] and not result["injections"]
    if arm == "Reactive-Stitch":
        assert all(set(e["reasons"]) <= {"actual_stagnation", "three_or_more_consecutive_nonzero_status"}
                   and e["reasons"] for e in result["events"])
        for slot in ("avoidance", "recovery"):
            assert recovery.requests[slot] <= 3 and recovery.accepts[slot] <= 1
        assert all(e["due_tick"] == e["trigger_tick"] + original.DELAY_TICKS for e in result["events"])
        assert all(b["trigger_tick"] - a["trigger_tick"] >= 150
                   for a, b in zip(result["events"], result["events"][1:]))
        assert all(j["gear_changes"] <= 1 for j in result["injections"])
        write(folder / "trigger_trace.json", recovery.observations)
    write(folder / "budget.json", dict(arm=arm, operational_search_requests=len(result["events"]),
                                      hybrid_astar_subattempts=sum(len(e["attempts"]) for e in result["events"]),
                                      injection_count=len(result["injections"]),
                                      second_passive_injection=arm == "Reactive-Stitch"
                                      and len(result["injections"]) == 2,
                                      requests_by_slot=dict(recovery.requests),
                                      injections_by_slot=dict(recovery.accepts)))
