#!/usr/bin/env python3
"""Run one frozen controller against a CARLA world, or compile with its original plant."""

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

from carla_plant import CarlaPlant, adapted_run, plant_factory
from cloud_scene import (connect, connection_args, cube_tiles, load_flat, manifest_for,
                         recorder_start, spawn_tiles, transform, verify_scene_faces)
from common import (CASE_IDS, DT, HERE, CoordinateFrame, case_data, cloud_import_paths,
                    read_json, save_json, sha256, verify_frozen, wrap_pi)
from scene_geometry import (audit_sat, box_footprints, box_horizontal_normals, interpolated_poses,
                      nominal_footprints, sample_times)
from vehicle_io import box_geometry, set_steering
import json


def controller(method):
    cloud_import_paths()
    if method in ("obca", "reactive"):
        import run_obca as module
    else:
        import runner as module
    return module


def setup_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    connection_args(cli)
    cli.add_argument("--case", choices=CASE_IDS, default="a06")
    cli.add_argument("--method", choices=("dompc", "obca", "reactive", "official"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--build-dir", type=Path, default=HERE / "build")
    cli.add_argument("--calibration", type=Path, default=HERE / "calibration_a06.json")
    cli.add_argument("--sw-delay-ms", type=int)
    cli.add_argument("--layout", choices=("native_union",),
                     help="Explicitly select the strict union where an open apron is the default")
    cli.add_argument("--accept-archive-wall-contact", action="store_true",
                     help="Acknowledge that the historical nominal trajectory crosses a retained wall")
    cli.add_argument("--ticks", type=int, help="Limit to an integration smoke test")
    cli.add_argument("--kinematic-smoke", action="store_true",
                     help="Compile and exercise both solver layers with the unmodified kinematic plant")
    return cli


def audit_rows(rows, manifest, live_box):
    time_values = np.array([r["t_s"] for r in rows])
    samples = sample_times(time_values)
    poses = interpolated_poses(time_values, np.array([r["rear_pose_mpc"] for r in rows]), samples)
    nominal, nominal_axes = nominal_footprints(poses)
    actor = np.array([r["actor_carla"] for r in rows])
    actor_interp = np.column_stack((
        *[np.interp(samples, time_values, actor[:, i]) for i in range(3)],
        *[np.interp(samples, time_values, np.unwrap(np.deg2rad(actor[:, i]))) for i in range(3, 6)],
    ))
    physical, axes_3d = box_footprints(actor_interp[:, :3], actor_interp[:, 3:],
                                       np.array(live_box["corners_actor_m"]))
    physical_axes = box_horizontal_normals(axes_3d, np.array(live_box["axes_actor"]))
    result = {}
    for group in ("walls", "obstacles"):
        result[group] = {}
        for key, vertices, axes, space in (("nominal", nominal, nominal_axes, "mpc"),
                                            ("carla_bbox", physical, physical_axes, "carla")):
            shapes = [{"id": item["id"], "vertices": item[space]["vertices"]}
                      for item in manifest[group]]
            result[group][key] = audit_sat(samples, vertices, axes, shapes)
    return result


def summary(rows, collisions, manifest, archive, sweep, sw_delay, box, metadata):
    mapped = {r["frame"]: r["t_s"] for r in rows}
    collisions = [event | {"t_s": mapped[event["frame"]]} for event in collisions
                  if event["frame"] in mapped]
    physical = any(group["carla_bbox"]["contact_samples"] for group in sweep.values())
    errors = []
    gx, gy, yaw = manifest["goal"]["mpc"]
    c, s = np.cos(yaw), np.sin(yaw)
    for row in rows:
        x, y, phi = row["rear_pose_mpc"]
        dx, dy = x - gx, y - gy
        errors.append([c * dx + s * dy, -s * dx + c * dy, float(np.rad2deg(wrap_pi(phi - yaw)))])
    speed = np.array([r["vx_mps"] for r in rows])
    angle = np.array([r["steer_measured_rad"] for r in rows])
    settled = (np.all(abs(np.array(errors)) < [.05, .05, 2.], axis=1) & (abs(speed) < .05))
    durations = np.convolve(settled.astype(int), np.ones(301, dtype=int), mode="valid") if len(rows) >= 301 else []
    stops = np.flatnonzero(np.asarray(durations) == 301)
    dwell = rows[int(stops[0]) + 300]["t_s"] if stops.size else None
    timings = np.array([r["acados_ms"] for r in rows[1:]])
    statuses = np.array([r["status"] for r in rows[1:]])
    first_contacts = [group["carla_bbox"]["first_contact_s"] for group in sweep.values()
                      if group["carla_bbox"]["first_contact_s"] is not None]
    first_contacts += [event["t_s"] for event in collisions]
    src_switches = archive.get("phase_changes", [])
    drive_rows = [r for r in rows[1:] if r["actual_gear"] != 0]
    applied_switches = [b["t_s"] for a, b in zip(drive_rows, drive_rows[1:])
                        if a["actual_gear"] * b["actual_gear"] < 0]
    keys = dict(topology_search=[event["trigger_s"] for event in archive.get("events", [])
                                 if "trigger_s" in event],
                requested_shift=src_switches, applied_shift=applied_switches,
                closest_obstacle=sweep["obstacles"]["carla_bbox"]["closest_time_s"],
                first_contact=min(first_contacts, default=None), stable_stop=dwell)
    return dict(schema_version=1, **metadata, success=bool(dwell is not None and not collisions and not physical),
                stable_stop_s=dwell, collision=bool(collisions or physical), simulated_s=rows[-1]["t_s"],
                solver_status_counts={str(int(k)): int(np.sum(statuses == k)) for k in np.unique(statuses)},
                acados_median_ms=float(np.median(timings)), acados_p95_ms=float(np.percentile(timings, 95)),
                tick_rpc_median_ms=float(np.median([r["tick_rpc_ms"] for r in rows[1:]])),
                tracking_rms=dict(
                    chassis_speed_mps=float(np.sqrt(np.mean([r["speed_tracking_error_mps"] ** 2 for r in rows[1:]]))),
                    mpc_longitudinal_mps=float(np.sqrt(np.mean([r["vx_minus_mpc_reference_mps"] ** 2 for r in rows[1:]]))),
                    body_lateral_mps=float(np.sqrt(np.mean([r["vy_mps"] ** 2 for r in rows[1:]]))),
                    delayed_steer_rad=float(np.sqrt(np.mean([r["steer_tracking_error_rad"] ** 2 for r in rows[1:]]))),
                ),
                end_error=dict(longitudinal_m=errors[-1][0], lateral_m=errors[-1][1],
                               yaw_deg=errors[-1][2], longitudinal_speed_mps=float(speed[-1])),
                actual_limits=dict(max_abs_speed_mps=float(abs(speed).max()),
                                   max_abs_steer_rad=float(abs(angle).max()),
                                   max_abs_steer_rate_rad_s=float((abs(np.diff(angle)) / DT).max()),
                                   max_abs_acceleration_mps2=max(abs(r["actual_acceleration_mps2"])
                                                                  for r in rows[1:])),
                software_delay_ms=sw_delay, bbox_geometry=box, landmarks_s=keys,
                sat_audit_dt_s=.001, sat_source_physics_dt_s=DT,
                physical_collision_events=collisions, swept_sat=sweep,
                controller_original_audit=archive)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def write_frames_csv(path, rows):
    expanded = []
    vectors = {
        "rear_pose_mpc": ("rear_x_m", "rear_y_m", "rear_yaw_rad"),
        "actor_carla": ("actor_x_m", "actor_y_m", "actor_z_m", "actor_pitch_deg", "actor_yaw_deg", "actor_roll_deg"),
        "tire_lat_slip_carla_deg": ("slip_fl_deg", "slip_fr_deg", "slip_rl_deg", "slip_rr_deg"),
    }
    for row in rows:
        data = {key: value for key, value in row.items() if key not in vectors}
        for key, columns in vectors.items():
            data.update(zip(columns, row.get(key) or [None] * len(columns), strict=True))
        expanded.append(data)
    columns = list(dict.fromkeys(k for row in expanded for k in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(expanded)


def run_one(args):
    if args.method == "official":
        args.method = "dompc"
    fingerprints = verify_frozen()
    if args.ticks is not None and args.ticks < 2:
        raise ValueError("Use at least two ticks")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    case = case_data(args.case)
    module = controller(args.method)
    build = args.build_dir.resolve() / ("dompc" if args.method == "dompc" else "angular")
    observe = None if args.kinematic_smoke else CarlaPlant.annotate
    entry = adapted_run(module, args.method, build, observe, max_ticks=args.ticks)

    def invoke():
        if args.method in ("obca", "reactive"):
            return entry(case, out / "controller_archive", args.ticks)
        entry(case, "official", out / "controller_archive")
        return read_json(out / "controller_archive" / case["id"] / "official/metrics.json")

    if args.kinematic_smoke:
        invocation = invoke()
        if not any(str(key) == "0" and count for key, count in invocation["solver_status_counts"].items()):
            raise RuntimeError(f"Kinematic smoke had no successful solver steps: {invocation}")
        save_json(out / "kinematic_smoke.json", dict(method=args.method, status="ok",
                  solver_status_counts=invocation["solver_status_counts"], frozen_sha256=verify_frozen()))
        return

    if (out / "metrics.json").exists() or (out / "run.log").exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    manifest = manifest_for(args.case, args.layout)
    if not manifest["precheck"]["physical_candidate"] and not args.accept_archive_wall_contact:
        conflict = manifest["precheck"]["final_walls"]
        raise RuntimeError(f"Archive crosses retained exterior walls at {conflict['first_contact_s']} s. "
                           "Use --accept-archive-wall-contact to run the physical comparison with those walls.")
    cal = read_json(args.calibration)
    if cal["frozen_sha256"] != fingerprints or not cal["version"].startswith("0.9.16"):
        raise RuntimeError("Calibration does not match the frozen controller and CARLA version")
    sw_delay = cal["sw_delay_default_ms"] if args.sw_delay_ms is None else args.sw_delay_ms
    carla, client = connect(args)
    world = load_flat(carla, client, render=False)
    coordinate = CoordinateFrame.from_manifest(manifest)
    cube_specs = list(cube_tiles(manifest["walls"] + manifest["obstacles"]))
    tile_actors, tile_report = spawn_tiles(carla, client, world, cube_specs, mesh_path=cal["mesh_path"])
    save_json(out / "scene_actors.json", dict(actor_to_fixture=tile_actors, tiles=cube_specs,
                                             layout=manifest["layout"], mesh_path=cal["mesh_path"]))
    world.tick()
    face_report = verify_scene_faces(carla, world, manifest["obstacles"])
    plants = []
    recording = False

    def factory(initial, prefix=False):
        nonlocal recording
        if prefix or plants or abs(initial[3]) > 1e-10 or abs(initial[4]) > 1e-10:
            raise RuntimeError("Physical adapter expects one initialization at rest with centered steering")
        x, y, yaw = coordinate.pose_to_carla(initial)
        tf = transform(carla, [x, y, .28], (0., yaw, 0.))
        rear = np.asarray(cal["candidates"][cal["vehicle"]]["rear_axle_actor_m"])
        offset = np.array(tf.get_matrix())[:3, :3] @ rear
        tf.location = carla.Location(x - offset[0], y - offset[1], .28)
        blueprint = world.get_blueprint_library().find(cal["vehicle"])
        blueprint.set_attribute("role_name", "dompc_ego")
        vehicle = world.spawn_actor(blueprint, tf)
        set_steering(carla, vehicle)
        for _ in range(120):
            vehicle.apply_control(carla.VehicleControl(brake=1., hand_brake=True))
            world.tick()
        recorder_start(client, out / "run.log")
        recording = True
        world.tick()  # The zero-time reference is the first recorded world frame.
        plant = CarlaPlant(carla, world, vehicle, coordinate, cal, sw_delay)
        plants.append(plant)
        if (np.linalg.norm(plant.x0[:2] - initial[:2]) > .03 or
                abs(wrap_pi(plant.x0[2] - initial[2])) > np.deg2rad(.5) or abs(plant.x0[3]) > .015):
            raise RuntimeError(f"Physical start drifted beyond initial tolerance: {plant.x0}")
        return plant, np.array([[0., *plant.x0, *plant.u0]])

    try:
        with plant_factory(module.bench.native, factory):
            archive = invoke()
    finally:
        if recording:
            client.stop_recorder()
        if plants:
            time.sleep(.15)
            plants[0].close()
            write_jsonl(out / "frames.jsonl", plants[0].rows)
            write_frames_csv(out / "frames.csv", plants[0].rows)
            save_json(out / "collision_events.json", plants[0].collisions)
    plant = plants[0]
    actual_box = box_geometry(carla, plant.actor)
    sweep = audit_rows(plant.rows, manifest, actual_box)
    metadata = dict(case=args.case, method=args.method, layout=manifest["layout"], vehicle=cal["vehicle"],
                    carla_version=client.get_server_version(), mesh_path=cal["mesh_path"],
                    manifest_sha256=sha256(HERE / f"scene_manifest_{args.case}.json"),
                    calibration_sha256=sha256(args.calibration), frozen_sha256=verify_frozen(),
                    rigid_tiles=tile_report, obstacle_face_ray_distances_m=face_report)
    result = summary(plant.rows, plant.collisions, manifest, archive, sweep, sw_delay, actual_box, metadata)
    save_json(out / "metrics.json", result)
    print({k: result[k] for k in ("case", "method", "success", "collision", "stable_stop_s")}, flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    run_one(setup_parser().parse_args())
