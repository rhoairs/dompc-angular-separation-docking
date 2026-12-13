"""Physical vehicle measurements and low-speed actuation calibration."""

import math

import numpy as np

from cloud_scene import angles, transform, xyz
from common import VEHICLE

GEAR_SWITCH_SPEED = .055


def tf_matrix(tf):
    return np.array(tf.get_matrix(), dtype=float)


def box_geometry(carla, vehicle):
    box = vehicle.bounding_box
    frame = transform(carla, xyz(box.location), angles(box.rotation))
    matrix = tf_matrix(frame)
    local = np.array([[a, b, c] for a in (-box.extent.x, box.extent.x)
                      for b in (-box.extent.y, box.extent.y) for c in (-box.extent.z, box.extent.z)])
    return dict(corners_actor_m=(local @ matrix[:3, :3].T + matrix[:3, 3]).tolist(),
                axes_actor=matrix[:3, :3].T.tolist(), center_actor_m=xyz(box.location).tolist(),
                extent_m=xyz(box.extent).tolist(), rotation_deg=angles(box.rotation).tolist())


def set_steering(carla, vehicle):
    physics = vehicle.get_physics_control()
    wheels = physics.wheels
    if len(wheels) != 4:
        raise RuntimeError("This adapter requires a four-wheel blueprint")
    for wheel in wheels[:2]:
        wheel.max_steer_angle = max(35., wheel.max_steer_angle)
    physics.wheels = wheels
    physics.steering_curve = [carla.Vector2D(0., 1.), carla.Vector2D(10., 1.),
                              carla.Vector2D(50., .8), carla.Vector2D(100., .55)]
    vehicle.apply_physics_control(physics)
    measured = vehicle.get_physics_control()
    if min(w.max_steer_angle for w in measured.wheels[:2]) < 34.99:
        raise RuntimeError("Front maximum steering angle update did not take effect")
    return [float(w.max_steer_angle) for w in measured.wheels]


def measured_geometry(carla, world, vehicle):
    # Two rigid transforms distinguish centimetres and metres, as well as
    # world-space and body-frame wheel locations.
    trials = []
    original = vehicle.get_transform()
    for xy, yaw in (((-56., -36.), 16.), ((-43., -32.), 118.)):
        vehicle.set_transform(transform(carla, [*xy, .30], (0., yaw, 0.)))
        for _ in range(30):
            vehicle.apply_control(carla.VehicleControl(brake=1., hand_brake=True))
            world.tick()
        tf = tf_matrix(vehicle.get_transform())
        wheels = vehicle.get_physics_control().wheels
        trials.append((tf, np.array([xyz(wheel.position) for wheel in wheels])))
    vehicle.set_transform(original)
    candidates = []
    for units, scale in (("cm", .01), ("m", 1.)):
        for mode in ("world", "actor"):
            samples = []
            for tf, raw in trials:
                p = raw * scale
                if mode == "world":
                    p = (p - tf[:3, 3]) @ tf[:3, :3]
                samples.append(p)
            p = np.mean(samples, axis=0)
            wb = np.mean(p[:2, 0]) - np.mean(p[2:, 0])
            width = (abs(p[0, 1] - p[1, 1]) + abs(p[2, 1] - p[3, 1])) / 2
            residual = float(np.max(np.abs(samples[0] - samples[1])))
            if (1.6 < wb < 5.5 and .8 < width < 3.
                and max(np.max(abs(p[:, 0])), np.max(abs(p[:, 1]))) < 5.5):
                candidates.append((residual, units, mode, p, float(wb)))
    if not candidates:
        raise RuntimeError("Could not resolve physical wheel positions under translation and rotation")
    residual, units, mode, p, wheelbase = min(candidates, key=lambda row: row[0])
    if residual > .08:
        raise RuntimeError(f"Wheel coordinate probe did not agree to 8 cm: {residual:.3f} m")
    box = box_geometry(carla, vehicle)
    rear = p[2:].mean(axis=0)
    rear[2] = 0.  # XY rear-axle control reference on the actor's planar body frame.
    corners = np.array(box["corners_actor_m"])
    dims = dict(lf=float(corners[:, 0].max() - rear[0]), lb=float(rear[0] - corners[:, 0].min()),
                width=float(np.ptp(corners[:, 1])), wheelbase=wheelbase)
    diff = {k: dims[k] - VEHICLE[k] for k in dims}
    score = sum((diff[k] / VEHICLE[k]) ** 2 for k in diff) ** .5
    return dict(box=box, wheel_centers_actor_m=p.tolist(), rear_axle_actor_m=rear.tolist(),
                dimensions_m=dims, error_m=diff, relative_l2_error=score,
                wheel_position_input=f"{mode}_{units}", probe_error_m=residual,
                wheel_max_steer_deg=[float(w.max_steer_angle) for w in wheels])


def telemetry_slip(vehicle):
    getter = getattr(vehicle, "get_telemetry_data", None)
    if getter is None:
        return None
    telemetry = getter()
    wheels = getattr(telemetry, "wheels", None)
    if wheels is None:
        return None
    values = [getattr(wheel, "lat_slip", None) for wheel in wheels]
    if len(values) != 4 or any(value is None or not math.isfinite(value) for value in values):
        return None
    return [float(value) for value in values]


def wheel_angles_deg(carla, vehicle):
    return [float(vehicle.get_wheel_steer_angle(getattr(carla.VehicleWheelLocation, name)))
            for name in ("FL_Wheel", "FR_Wheel")]


def effective_delta(carla, vehicle):
    # Average curvatures of both front wheels to approximate bicycle steer.
    return float(np.arctan(np.tan(np.deg2rad(wheel_angles_deg(carla, vehicle))).mean()))


def body_velocity(vehicle, rear_axle):
    tf = tf_matrix(vehicle.get_transform())
    offset = tf[:3, :3] @ np.asarray(rear_axle)
    # CARLA reports angular velocity in deg/s. Convert to right-hand
    # cross-product convention for the numerical world-coordinate basis.
    angular = np.deg2rad(xyz(vehicle.get_angular_velocity()))
    velocities = tf[:3, :3].T @ (xyz(vehicle.get_velocity()) + np.cross(angular, offset))
    return velocities


def actor_pose(vehicle):
    tf = vehicle.get_transform()
    return [*xyz(tf.location).tolist(), *angles(tf.rotation).tolist()]
