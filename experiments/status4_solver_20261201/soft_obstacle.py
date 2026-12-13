"""Repeat scenario one with acados-native linear-quadratic slack penalties."""
import argparse
import inspect
import json
from time import perf_counter_ns

import numpy as np
from casadi import Function

from experiment import BASE_CASE, HERE, HPIPM, OUT, array_values, bench, raw_qp_stats
from layout import Obstacles, audit, vertices_for_rows
from witness import physical_metrics


PHYSICAL_MARGIN = 0.06
VIRTUAL_BUFFER = 0.08
L1 = 5e3
L2 = 1e4
RTI_AUDIT_TOL = 1e-6


def vertex_to_edge_vector(vertices, polygons):
    edges = np.roll(polygons, -1, axis=1) - polygons
    offsets = vertices[:, :, None, :] - polygons[:, None, :, :]
    fraction = np.sum(offsets * edges[:, None, :, :], axis=-1) / np.sum(edges**2, axis=-1)[:, None, :]
    vectors = edges[:, None, :, :] * np.clip(fraction, 0, 1)[..., None] - offsets
    vectors = vectors.reshape(len(vectors), -1, 2)
    squared = np.sum(vectors**2, axis=-1)
    ind = np.argmin(squared, axis=1)
    rows = np.arange(len(vectors))
    return vectors[rows, ind], squared[rows, ind]


def closest_planes(box, poses, obstacle):
    separated = np.flatnonzero(obstacle.gaps(poses).ravel() > 1e-8)
    if separated.size == 0:
        return separated, np.empty((0, 3))
    car = bench.corners(poses[separated])
    fixed = np.broadcast_to(box, car.shape)
    from_car, car_distance = vertex_to_edge_vector(car, fixed)
    from_obs, obs_distance = vertex_to_edge_vector(fixed, car)
    direction = np.where((car_distance <= obs_distance)[:, None], from_car, -from_obs)
    normal = direction / np.linalg.norm(direction, axis=1)[:, None]
    intercept = np.min(normal @ box.T, axis=1) - bench.BUFFER
    return separated, np.column_stack((normal, intercept))


def inflate(schedule, aisle_margin, mpc_margin, box=None, obstacle=None, guarded=False):
    previous_margins = np.r_[bench.BUFFER, np.repeat(aisle_margin, 8)]

    def select(poses, planner):
        planes = schedule(poses, planner).copy()
        assert planes.shape[1:] == (9, 3)
        if box is not None and planner.previous_prediction is not None:
            last_forward, last = planner.previous_prediction
            if last_forward == planner.path.is_segment_forward():
                # Use each stage's closest points. Retain the witness-derived plane for an overlap.
                separated, candidates = closest_planes(box, last[1:, :3], obstacle)
                if guarded:
                    if len(separated) != len(planes)-1:
                        separated = separated[:0]
                        candidates = candidates[:0]
                    else:
                        axes = planes[separated+1, 0, :2]
                        car = bench.corners(last[separated+1])
                        gap = (planes[separated+1, 0, 2] + bench.BUFFER
                               - np.einsum("ni,nci->nc", axes, car).max(axis=1))
                        agree = (np.einsum("ni,ni->n", axes, candidates[:, :2]) >= 0.94) & (gap >= PHYSICAL_MARGIN)
                        separated, candidates = separated[agree], candidates[agree]
                planes[separated+1, 0] = candidates
        norms = np.linalg.norm(planes[:, :, :2], axis=-1)
        assert np.all((norms == 0) | np.isclose(norms, 1))
        planes[:, :, 2] -= norms * (mpc_margin - previous_margins)
        return planes

    return select


def refine_active_prediction(solver, planner, soft, obstacle, statuses, first_time):
    """Repeat RTI at an updated iterate with the same per-stage separating planes."""
    fields = ("x", "u", "pi", "lam", "sl", "su")

    def score():
        record, _ = soft.inspect(planner)
        x = solver.get_flat("x").reshape(soft.nodes+1, -1)
        sat = float(obstacle.gaps(x[:, :3]).min())
        slack = record["max_geometric_slack_m"]
        clearance = record["lower_bound_predicted_halfplane_clearance_m"]
        checks = (max(0., PHYSICAL_MARGIN - sat),
                  max(0., slack - (soft.buffer - 1e-4), PHYSICAL_MARGIN - clearance))
        return checks + (slack,)

    best_score = score()
    if best_score[:2] == (0., 0.):
        return first_time
    best = [solver.get_flat(field) for field in fields]
    total_time = first_time
    for attempt in range(2):
        status = int(solver.solve())
        statuses.append(status)
        total_time += float(solver.get_stats("time_tot"))
        if status != 0:
            break
        candidate_score = score()
        if candidate_score < best_score:
            best_score = candidate_score
            best = [solver.get_flat(field) for field in fields]
        if candidate_score[:2] == (0., 0.):
            return total_time
    for field, value in zip(fields, best):
        solver.set_flat(field, value)
    return total_time


class SoftConstraints:
    def __init__(self, scope, weights, buffer):
        self.scope = scope
        self.weights = weights
        self.buffer = buffer
        self.mpc_margin = PHYSICAL_MARGIN + buffer

    def configure(self, ocp, pose_cost):
        assert ocp.model.con_h_expr_0.shape[0] == 6
        assert ocp.constraints.idxsh_0.size == 0
        self.nodes = ocp.solver_options.N_horizon
        self.path_size = len(ocp.constraints.lh)
        self.end_size = len(ocp.constraints.lh_e)
        assert (self.path_size, self.end_size) == (48, 42)
        # The four corner rows per plane were appended to each expression.
        self.path_offset = self.path_size - 36
        self.end_offset = self.end_size - 36
        begin_path = 0 if self.scope == "all_h" else self.path_offset
        begin_end = 0 if self.scope == "all_h" else self.end_offset
        self.path_ids = np.arange(begin_path, self.path_size)
        self.end_ids = np.arange(begin_end, self.end_size)
        ocp.constraints.idxsh = self.path_ids
        ocp.constraints.idxsh_e = self.end_ids
        for suffix, size, (linear, quadratic) in zip(("", "_e"), (len(self.path_ids), len(self.end_ids)), self.weights):
            for key, weight in (("zl", linear), ("zu", linear), ("Zl", quadratic), ("Zu", quadratic)):
                setattr(ocp.cost, key + suffix, np.full(size, weight))

        m = ocp.model
        self.h = Function("path_h", [m.x, m.u, m.p], [m.con_h_expr]).map(self.nodes - 1)
        self.h_end = Function("end_h", [m.x, m.p], [m.con_h_expr_e])
        self.h_initial = Function("initial_h", [m.x, m.u, m.p], [m.con_h_expr_0])
        self.lh = ocp.constraints.lh.copy()
        self.lh_end = ocp.constraints.lh_e.copy()
        self.lh_initial = ocp.constraints.lh_0.copy()
        self.cost_path = Function("path_cost", [m.x, m.u, m.p], [m.cost_expr_ext_cost]).map(self.nodes)
        self.cost_end = Function("end_cost", [m.x, m.p], [m.cost_expr_ext_cost_e])
        self.cost_pose = Function("end_pose_cost", [m.x, m.p], [pose_cost])
        self.stage_dt = ocp.solver_options.tf / self.nodes

    def factory(self, original):
        marker = '    json_filename: str = "acados_" + suffix + ".json"'
        source = inspect.getsource(original)
        assert source.count(marker) == 1
        source = source.replace(marker, '    configure_soft_constraints(ocp, e_N.T @ Q_N @ e_N)\n' + marker)
        scope = dict(original.__globals__, USE_CYTHON=False, configure_soft_constraints=self.configure)
        exec(compile(source, "<scenario one native soft OCP>", "exec"), scope)
        return scope[original.__name__]

    def split_slacks(self, v):
        end_count = len(self.end_ids)
        return v[:-end_count].reshape(self.nodes - 1, len(self.path_ids)), v[-end_count:]

    def inspect(self, planner):
        solver = planner.solver.solver
        sl, sl_end = self.split_slacks(solver.get_flat("sl"))
        su, su_end = self.split_slacks(solver.get_flat("su"))
        x = solver.get_flat("x").reshape(self.nodes + 1, -1)
        u = solver.get_flat("u").reshape(self.nodes, -1)
        p = planner.param_setter.all_param
        lower_path = np.asarray(self.h(x[1:-1].T, u[1:].T, p[:, 1:-1])).T - self.lh
        lower_end = np.asarray(self.h_end(x[-1], p[:, -1])).ravel() - self.lh_end
        lower_initial = np.asarray(self.h_initial(x[0], u[0], p[:, 0])).ravel() - self.lh_initial
        geometry = np.vstack((lower_path[:, self.path_offset:], lower_end[self.end_offset:]))
        plane, corners = planner.current_planes[1:], bench.corners(x[1:])
        direct_gaps = plane[:, :, 2, None] - np.einsum("npa,nca->npc", plane[:, :, :2], corners)
        if np.isfinite(geometry).all():
            np.testing.assert_allclose(geometry, direct_gaps.reshape(-1, 36), rtol=0, atol=1e-8)
        active = np.repeat(np.linalg.norm(plane[:, :, :2], axis=-1) > 0, 4, axis=1)
        geometry_sl = np.vstack((sl[:, -36:], sl_end[-36:]))
        geometry_su = np.vstack((su[:, -36:], su_end[-36:]))
        remaining = geometry + self.mpc_margin
        slack_ineq = max(0.0, -float(np.min(lower_path[:, self.path_ids] + sl)),
                         -float(np.min(lower_end[self.end_ids] + sl_end)))
        hard_gap = min(float(lower_initial.min()), float(np.min(lower_path[:, :self.path_offset])),
                       float(np.min(lower_end[:self.end_offset])))
        maximums = dict(
            max_sl=float(max(sl.max(), sl_end.max())),
            max_su=float(max(su.max(), su_end.max())),
            max_geometric_slack_m=float(max(geometry_sl.max(), geometry_su.max())),
            max_uninflated_safety_shortfall_m=max(0.0, -float(np.min(geometry + self.buffer))),
            lower_bound_predicted_halfplane_clearance_m=float(remaining[active].min()),
            nonlinear_softened_lower_violation=slack_ineq,
            original_h_0_lower_violation=max(0.0, -float(lower_initial.min())),
            original_h_lower_violation=max(0.0, -hard_gap),
        )
        loc = np.unravel_index(int(np.argmax(geometry_sl)), geometry_sl.shape)
        maximums.update(geometric_max_slack_node=int(loc[0])+1,
                        geometric_max_slack_plane=int(loc[1])//4,
                        geometric_max_slack_corner=int(loc[1])%4)
        return maximums, (sl, su, sl_end, su_end)

    def capture(self, planner, slacks, record, box, folder, seed):
        solver = planner.solver.solver
        x = solver.get_flat("x").reshape(self.nodes + 1, -1)
        u = solver.get_flat("u").reshape(self.nodes, -1)
        p = planner.param_setter.all_param.T.copy()
        planes = planner.current_planes.copy()
        k = record["geometric_max_slack_node"]
        sl, su, sl_end, su_end = slacks
        near = Obstacles([box])
        sat = near.gaps(x[:, :3]).ravel()
        euclidean = near.distance(x[:, :3])

        def penalty(lower, upper, weights):
            linear, quadratic = weights
            return linear * (lower + upper) + 0.5 * quadratic * (lower**2 + upper**2)

        run_penalties = self.stage_dt * penalty(sl, su, self.weights[0])
        end_penalties = penalty(sl_end, su_end, self.weights[1])
        running_cost = float(self.stage_dt * np.sum(self.cost_path(x[:-1].T, u.T, p[:-1].T)))
        terminal_cost = float(self.cost_end(x[-1], p[-1]))
        native_cost = float(solver.get_cost())
        sum_penalties = float(run_penalties.sum() + end_penalties.sum())
        reconstructed_cost = running_cost + terminal_cost + sum_penalties
        if not np.isclose(native_cost, reconstructed_cost, rtol=1e-9, atol=1e-6):
            raise ValueError((native_cost, reconstructed_cost))
        frame = dict(
            **record, horizon_nodes=self.nodes, peak_signed_sat_gap_m=float(sat[k]),
            peak_signed_distance_m=float(euclidean[k]),
            min_signed_sat_gap_m=float(sat.min()), min_signed_sat_gap_node=int(sat.argmin()),
            first_normal=planes[1, 0, :2].tolist(), peak_normal=planes[k, 0, :2].tolist(),
            penultimate_normal=planes[-2, 0, :2].tolist(),
            first_and_peak_normals_equal=bool(np.array_equal(planes[1, 0, :2], planes[k, 0, :2])),
            signed_sat_gap_all_nodes_m=sat.tolist(),
            cost=dict(terminal_pose=float(self.cost_pose(x[-1], p[-1])), terminal_full=terminal_cost,
                      peak_stage_obstacle_slack=float(end_penalties[:4].sum() if k == self.nodes else run_penalties[k-1, :4].sum()),
                      terminal_obstacle_slack=float(end_penalties[:4].sum()),
                      obstacle_slack_horizon=float(run_penalties[:, :4].sum()+end_penalties[:4].sum()),
                      all_cartesian_slack_horizon=sum_penalties, total_ocp=native_cost),
        )
        bench.dump(folder / f"frame_{record['tick']:05d}.json", frame)
        np.savez_compressed(folder / f"frame_{record['tick']:05d}.npz", x=x, u=u, p=p, planes=planes,
                            box=box, x_before=seed[0], u_before=seed[1], x0_dead_time=planner.x0_dead_time)
        print("CAPTURE",json.dumps(frame),flush=True)


def run(scope, job=None, deadline=None, capture_ticks=(), weights=((L1, L2), (L1, L2)), stagewise=False,
        guarded=False, relinearize=False, buffer=VIRTUAL_BUFFER, no_offline_warm=False, online_planes=False,
        online_seed=False):
    job = job or f"soft_penalty_{scope}"
    folder = OUT / job
    folder.mkdir(exist_ok=True)
    bench.HERE = HERE / "builds" / job
    bench.OUT = OUT
    if deadline is not None:
        bench.DEADLINE = deadline
    from aisle import MARGIN

    soft = SoftConstraints(scope, weights, buffer)
    bench.native.original_solver = soft.factory(bench.native.original_solver)
    samples = []
    slack_data = []
    case = json.loads(BASE_CASE.read_text())
    if no_offline_warm:
        case["warm_start"] = False
    if online_planes:
        import aisle
        import schedule
        from online_halfplanes import aisle_schedule, obstacle_schedule

        assert no_offline_warm
        case.pop("witness_id", None)
        aisle.chart = aisle_schedule
        schedule.load_schedule = obstacle_schedule
    (folder / "effective_case.json").write_text(json.dumps(case, indent=2)+"\n")
    box = np.asarray(case["verts"])
    obstacle = Obstacles([box])
    seed_generator = None
    if online_seed:
        from online_seed import GeometricSeed

        seed_generator = GeometricSeed(box)
    assert not capture_ticks or scope == "cartesian"

    with (folder / "every_solve.jsonl").open("w", buffering=1) as log:
        class Inspect(bench.Planner):
            def __init__(self, schedule, warm, guide_strength):
                self.previous_prediction = None
                self.used_offline_warm = False
                select = inflate(schedule, MARGIN, soft.mpc_margin, box if stagewise else None, obstacle, guarded)

                def timed_schedule(poses, planner):
                    start = perf_counter_ns()
                    result = select(poses, planner)
                    self.halfplane_selection_ms = (perf_counter_ns()-start)*1e-6
                    return result

                def counted_warm(planner):
                    result = warm(planner)
                    self.used_offline_warm = result is not None
                    return result

                warm_callback = counted_warm if warm is not None else seed_generator
                super().__init__(timed_schedule, warm_callback, guide_strength)

            def run_mpc(self):
                solver = self.solver.solver
                record = {}
                attempts = []
                solve_time = None
                tick = int(round(self.t_ros4vis / bench.DT))
                capture = tick in capture_ticks
                if capture:
                    seed = (solver.get_flat("x"), solver.get_flat("u"))

                def observe():
                    nonlocal solve_time
                    status = int(solver.solve())
                    if relinearize:
                        attempts.append(status)
                        solve_time = float(solver.get_stats("time_tot"))
                        if status == 0:
                            solve_time = refine_active_prediction(solver, self, soft, obstacle, attempts, solve_time)
                    self.solver.status = status
                    if status:
                        qp, iters = raw_qp_stats(solver)
                        record.update(hpipm_status=qp, hpipm_label=HPIPM.get(qp), hpipm_iterations=iters)
                    return status

                self.solver.solve = observe
                try:
                    super().run_mpc()
                finally:
                    del self.solver.solve
                if relinearize:
                    self.time_tot = solve_time
                    record["attempt_statuses"] = attempts
                maxima, slacks = soft.inspect(self)
                record.update(tick=tick, time_s=tick*bench.DT, acados_status=int(self.solver.status),
                              offline_warm_used=self.used_offline_warm, halfplane_selection_ms=self.halfplane_selection_ms,
                              residuals=array_values(self.residuals), **maxima)
                if stagewise or weights[0][0] != L1:
                    prediction = solver.get_flat("x").reshape(soft.nodes+1, -1)
                    sat_nodes = obstacle.gaps(prediction[:, :3]).ravel()
                    record.update(predicted_min_sat_m=float(sat_nodes.min()),
                                  predicted_min_sat_node=int(sat_nodes.argmin()))
                    if self.solver.status == 0:
                        self.previous_prediction = (self.path.is_segment_forward(), prediction)
                    else:
                        self.previous_prediction = None
                if capture:
                    soft.capture(self, slacks, record, box, folder, seed)
                log.write(json.dumps(record, allow_nan=False)+"\n")
                samples.append(record)
                slack_data.append(slacks)

        bench.Planner = Inspect
        bench.run(job, case)

    np.savez_compressed(folder / "slacks.npz", time_s=[s["time_s"] for s in samples],
                        **{name: np.stack(data) for name, data in zip(("sl", "su", "sl_e", "su_e"), zip(*slack_data))})
    traj = np.genfromtxt(folder / "trajectory.csv", delimiter=",", names=True)
    spatial = audit(traj["t"], vertices_for_rows(traj), traj["forward"] < .5, case["verts"])
    physical = physical_metrics(traj["v"], traj["a"], traj["delta"])
    outcome = json.loads((folder / "run.json").read_text())
    config_path = bench.HERE / "native/aisle_obstacle/native/external/ocp/acados_ocp.json"
    config = json.loads(config_path.read_text())
    dims = config["dims"]
    assert (dims["ns_0"], dims["ns"], dims["ns_e"]) == (0, len(soft.path_ids), len(soft.end_ids))
    assert config["constraints"]["idxsh_0"] == []
    assert config["constraints"]["idxsh"] == soft.path_ids.tolist()
    assert config["constraints"]["idxsh_e"] == soft.end_ids.tolist()
    config_cost = config["cost"]
    for suffix, (linear, quadratic) in zip(("", "_e"), weights):
        for name, weight in (("zl", linear), ("zu", linear), ("Zl", quadratic), ("Zu", quadratic)):
            assert np.all(np.asarray(config_cost[name+suffix]) == weight)
    biggest = max(samples, key=lambda s: s["max_geometric_slack_m"])
    min_predicted = min(samples, key=lambda s: s["lower_bound_predicted_halfplane_clearance_m"])
    max_native_slack = max(max(s["max_sl"], s["max_su"]) for s in samples)
    min_obs = spatial["obstacle"]["continuous_interp_lower_bound_m"]
    min_boundary = spatial["original_boundary"]["continuous_interp_lower_bound_m"]
    result = dict(
        **outcome, **spatial, **physical, soft_scope=scope,
        native_slack_dims={key: dims[key] for key in ("ns_0", "ns", "ns_e")},
        stagewise_previous_prediction=stagewise, guard_against_pass_side_change=guarded,
        relinearize_when_buffer_at_risk=relinearize,
        uses_offline_witness_planes=not online_planes,
        offline_warm_start_cycles=sum(s["offline_warm_used"] for s in samples),
        halfplane_selection_p95_ms=float(np.quantile([s["halfplane_selection_ms"] for s in samples], .95)),
        weights=dict(path=list(weights[0]), terminal=list(weights[1])), physical_margin_m=PHYSICAL_MARGIN, virtual_buffer_m=buffer,
        mpc_clearance_m=soft.mpc_margin, max_native_slack=max_native_slack,
        max_geometric_slack_m=biggest["max_geometric_slack_m"], largest_geometric_slack_at=biggest,
        worst_predicted_halfplane_clearance=min_predicted,
        count_geometric_slack_ge_buffer=sum(s["max_geometric_slack_m"] >= buffer for s in samples),
        count_predicted_below_physical_margin=sum(s["max_uninflated_safety_shortfall_m"] > RTI_AUDIT_TOL for s in samples),
        closed_loop_safe_dock=bool(outcome["reached_tolerance"] and physical["physical_limit_count"] == 0
                                   and min(min_obs, min_boundary) > PHYSICAL_MARGIN),
        user_status_and_slack_criteria=bool(outcome["status_counts"].get("4", 0) == 0 and max_native_slack < buffer),
    )
    if "predicted_min_sat_m" in samples[0]:
        result.update(
            worst_predicted_sat=min(samples, key=lambda s: s["predicted_min_sat_m"]),
            count_predictions_with_node_overlap=sum(s["predicted_min_sat_m"] < -1e-7 for s in samples),
        )
    if relinearize:
        result.update(total_solver_attempts=sum(len(s["attempt_statuses"]) for s in samples),
                      raw_attempt_status_four=sum(s["attempt_statuses"].count(4) for s in samples))
    if seed_generator is not None:
        result.update(online_seed_attempts=seed_generator.attempts, online_seed_insertions=seed_generator.successes)
    bench.dump(folder / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scope", choices=("all_h", "cartesian"))
    cli.add_argument("--job")
    cli.add_argument("--deadline", type=float)
    cli.add_argument("--capture", type=int, nargs="*", default=[])
    cli.add_argument("--strong-penalty", action="store_true")
    cli.add_argument("--equal-terminal-penalty", action="store_true")
    cli.add_argument("--buffer", type=float, default=VIRTUAL_BUFFER)
    cli.add_argument("--no-offline-warm", action="store_true")
    cli.add_argument("--online-planes", action="store_true")
    cli.add_argument("--online-seed", action="store_true")
    cli.add_argument("--stagewise", action="store_true")
    cli.add_argument("--route-guard", action="store_true")
    cli.add_argument("--relinearize", action="store_true")
    args = cli.parse_args()
    if args.route_guard and not args.stagewise:
        cli.error("--route-guard requires --stagewise")
    if args.equal_terminal_penalty and not args.strong_penalty:
        cli.error("--equal-terminal-penalty requires --strong-penalty")
    if args.online_planes and not args.no_offline_warm:
        cli.error("--online-planes requires --no-offline-warm")
    if args.online_seed and not args.online_planes:
        cli.error("--online-seed requires --online-planes")
    if not np.isfinite(args.buffer) or args.buffer <= 0:
        cli.error("--buffer must be finite and positive")
    weights = ((1e5, 2e5), (5e4, 1e5)) if args.strong_penalty else ((L1, L2), (L1, L2))
    if args.equal_terminal_penalty:
        weights = (weights[0], weights[0])
    run(args.scope, args.job, args.deadline, args.capture, weights, args.stagewise, args.route_guard,
        args.relinearize, args.buffer, args.no_offline_warm, args.online_planes, args.online_seed)
