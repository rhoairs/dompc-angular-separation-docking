"""Synchronous CARLA plant with the external SimVehicle interface used by the frozen loops."""

from collections import deque
from contextlib import contextmanager
from inspect import getsource
from time import perf_counter_ns

import numpy as np

from cloud_scene import xyz
from common import DT, wrap_pi
from vehicle_io import GEAR_SWITCH_SPEED, actor_pose, body_velocity, effective_delta, telemetry_slip


DOCKING_CORRECTION_RADIUS_M = 3.
DOCKING_MOTION_THRESHOLD_MPS = .02
STOPPED_DOCKING_MOTION_THRESHOLD_MPS = .005


def terminal_motion_direction(predicted_speeds, threshold=DOCKING_MOTION_THRESHOLD_MPS):
    """Require consistent signed motion beyond the delay-compensated node zero."""
    if len(predicted_speeds) != 3 or not np.all(np.isfinite(predicted_speeds)):
        return 0
    forward = np.count_nonzero(predicted_speeds >= threshold)
    reverse = np.count_nonzero(predicted_speeds <= -threshold)
    if forward >= 2 and reverse == 0:
        return 1
    if reverse >= 2 and forward == 0:
        return -1
    return 0


class CommandDelay:
    def __init__(self, milliseconds, initial_delta=0., initial_gear=1):
        if not 0 <= milliseconds <= 500 or milliseconds % 10:
            raise ValueError("Software delay must be a multiple of 10 ms in [0, 500]")
        self.queued = deque([(0., initial_delta, initial_gear, 0, None)] * (milliseconds // 10))

    def advance(self, a, delta, gear, tick):
        return self.advance_with_motion(a, delta, gear, tick, None)[:4]

    def advance_with_motion(self, a, delta, gear, tick, motion_direction):
        self.queued.append((float(a), float(delta), gear, tick, motion_direction))
        return self.queued.popleft()


class Chassis:
    # Measured low-speed throttle offsets shared by all controller arms.
    PROPULSION_BIAS_BY_VEHICLE = {
        "vehicle.tesla.model3": {1: .075, -1: .22},
        "vehicle.seat.leon": {1: .096, -1: .098},
    }
    SPEED_KP = 1.8
    SPEED_KI = .9
    REFERENCE_LEAD_MPS = .32
    STOP_TICKS_TO_SHIFT = 3
    INTENT_TICKS_TO_SHIFT = 10
    SHIFT_COOLDOWN_TICKS = round(.30 / DT)
    CORRECTION_ACCEL_THRESHOLD_MPS2 = .008
    STOP_SPEED_MPS = .025
    STOP_REFERENCE_MPS = .008

    def __init__(self, calibration, initial_speed=None):
        self.calibration = calibration
        table = np.array(calibration["steer_control_vs_carla_rad"])
        self.steer_controls, self.carla_wheel_angle = table.T
        self.gear = 1
        self.path_gear = 1
        self.pending_path_gear = None
        self.waiting_for_gear = False
        self.shift_cooldown = 0
        self.opposite_ticks = 0
        self.speed_reference = initial_speed
        self.propulsion_bias = self.PROPULSION_BIAS_BY_VEHICLE.get(
            calibration.get("vehicle"), {1: 0., -1: 0.})
        self.speed_integral = 0.
        self.filtered_acceleration = 0.
        self.near_stop = 0

    def stopped_for_correction(self, speed):
        return (abs(speed) < self.STOP_SPEED_MPS
                and (self.speed_reference is None or self.speed_reference < self.STOP_REFERENCE_MPS))

    def _gear_target(self, a, gear_request, motion_direction, speed):
        # None means that corrections are disabled. Zero means docking is
        # active but the prediction has not established a motion direction.
        if gear_request != self.path_gear or motion_direction is None:
            self.path_gear = gear_request
            self.pending_path_gear = gear_request if gear_request != self.gear else None
        if self.pending_path_gear is not None:
            self.opposite_ticks = 0
            return self.pending_path_gear, "planned"
        opposing = (motion_direction == -self.gear
                    and motion_direction * a > self.CORRECTION_ACCEL_THRESHOLD_MPS2)
        stopped = self.stopped_for_correction(speed)
        self.opposite_ticks = self.opposite_ticks + 1 if opposing and stopped else 0
        if self.opposite_ticks >= self.INTENT_TICKS_TO_SHIFT:
            return -self.gear, "terminal_correction"
        return self.gear, None

    def _braked(self, steer, brake, gear_action):
        self.speed_reference = 0.
        self.speed_integral = 0.
        return dict(throttle=0., brake=brake, steer=steer, gear=self.gear,
                    speed_ref_mps=0., gear_action=gear_action)

    def control(self, a, delta, gear_request, speed, measured_acceleration,
                speed_limit=np.inf, hold=False, *, motion_direction=None, actual_gear=None):
        self.shift_cooldown = max(0, self.shift_cooldown - 1)
        steer = float(np.interp(-delta, self.carla_wheel_angle, self.steer_controls))
        if hold:
            self.near_stop = 0
            self.opposite_ticks = 0
            return self._braked(steer, .40, "hold_goal")

        self.near_stop = self.near_stop + 1 if abs(speed) <= GEAR_SWITCH_SPEED else 0
        if self.waiting_for_gear:
            if actual_gear is None or actual_gear * self.gear <= 0:
                return self._braked(steer, .65, "awaiting_gear")
            self.waiting_for_gear = False

        target_gear, reason = self._gear_target(a, gear_request, motion_direction, speed)
        if target_gear != self.gear:
            if self.near_stop < self.STOP_TICKS_TO_SHIFT or self.shift_cooldown:
                return self._braked(steer, .65, f"pending_{reason}")
            self.gear = target_gear
            self.pending_path_gear = None
            self.waiting_for_gear = actual_gear is not None
            self.shift_cooldown = self.SHIFT_COOLDOWN_TICKS
            self.near_stop = 0
            self.opposite_ticks = 0
            self.filtered_acceleration = 0.
            return self._braked(steer, .65, f"shift_{reason}")

        self.filtered_acceleration += .15 * (measured_acceleration - self.filtered_acceleration)
        requested, speed_along = self.gear * a, self.gear * speed
        if self.speed_reference is None:
            self.speed_reference = max(0., speed_along)
        reference_limit = min(speed_limit, max(0., speed_along) + self.REFERENCE_LEAD_MPS)
        self.speed_reference = float(np.clip(self.speed_reference + requested * DT, 0., reference_limit))
        if self.stopped_for_correction(speed) and requested <= 0.:
            return self._braked(steer, .40, "stopped")
        speed_error = self.speed_reference - speed_along
        cal = self.calibration["drive"][str(self.gear)]
        gain_drive = cal["throttle_gain_mps2_per_unit"]
        bias = self.propulsion_bias[self.gear] * min(1., self.speed_reference / .06)
        action = (requested + self.SPEED_KP * speed_error + self.SPEED_KI * self.speed_integral
                  + .12 * (requested - self.gear * self.filtered_acceleration))
        # Offset rolling resistance while a nonzero speed is requested. A
        # negative total effort still invokes calibrated physical braking.
        action += bias * gain_drive
        gain = gain_drive if action >= 0. else cal["brake_gain_mps2_per_unit"]
        value = action / gain
        if abs(value) < 1. or (value * speed_error < 0.):
            self.speed_integral = float(np.clip(self.speed_integral + speed_error * DT, -.7, .7))
        return dict(throttle=float(np.clip(value, 0., 1.)), brake=float(np.clip(-value, 0., 1.)),
                    steer=steer, gear=self.gear, speed_ref_mps=self.gear * self.speed_reference,
                    gear_action="tracking")


class CarlaPlant:
    def __init__(self, carla, world, actor, coordinate, calibration, sw_delay_ms):
        self.carla, self.world, self.actor = carla, world, actor
        self.frame = coordinate
        self.geometry = calibration["candidates"][calibration["vehicle"]]
        self.rear_axle = np.asarray(self.geometry["rear_axle_actor_m"])
        self.chassis = Chassis(calibration, initial_speed=0.)
        self.delay = CommandDelay(sw_delay_ms)
        self.requested_gear = 1
        self.motion_direction = None
        self.speed_limit = np.inf
        self.hold_goal = False
        self.x0 = None
        self.u0 = np.zeros(2)
        self.x0_prev = None
        self.collisions = []
        self.rows = []
        self._sample(0., self.world.get_snapshot().frame, {})
        self.x0_prev = self.x0.copy()

        bp = world.get_blueprint_library().find("sensor.other.collision")
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=actor)
        self.sensor.listen(self._collision_event)

    def _collision_event(self, event):
        self.collisions.append(dict(frame=event.frame, timestamp_s=event.timestamp,
                                    actor_id=event.other_actor.id, actor_type=event.other_actor.type_id,
                                    normal_impulse=xyz(event.normal_impulse).tolist()))

    def _sample(self, sim_time, frame, command):
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError(f"Multiple tick owners: expected frame {frame}, observed {snapshot.frame}")
        tf = self.actor.get_transform()
        matrix = np.array(tf.get_matrix())
        axle = matrix[:3, :3] @ self.rear_axle + matrix[:3, 3]
        px, py, yaw = self.frame.pose_to_mpc([*axle[:2], tf.rotation.yaw])
        if self.x0 is not None:
            yaw = self.x0[2] + wrap_pi(yaw - self.x0[2])
        velocity = body_velocity(self.actor, self.rear_axle)
        lat_slip = telemetry_slip(self.actor)
        self.x0 = np.array([px, py, yaw, velocity[0]])
        self.u0[1] = -effective_delta(self.carla, self.actor)
        self.rows.append(dict(t_s=sim_time, frame=frame, world_timestamp_s=snapshot.timestamp.elapsed_seconds,
                              rear_pose_mpc=self.x0[:3].tolist(), actor_carla=actor_pose(self.actor),
                              rear_height_m=float(axle[2]), vx_mps=float(velocity[0]),
                              vy_mps=float(-velocity[1]), steer_measured_rad=float(self.u0[1]),
                              tire_lat_slip_carla_deg=lat_slip, **command))

    def integrate(self, a_ctrl, delta_ctrl, t_ros, errors=False, runtime_errors=False):
        if errors or runtime_errors:
            raise ValueError("Synthetic plant errors are unavailable in this physical experiment")
        if abs(t_ros - len(self.rows) * DT) > 1e-7:
            raise RuntimeError("Control time does not match physical tick count")
        self.x0_prev = self.x0.copy()
        a, delta, gear, queued_tick, queued_motion = self.delay.advance_with_motion(
            a_ctrl, delta_ctrl, self.requested_gear, len(self.rows) - 1, self.motion_direction)
        # Discard stale reversal intent when the latest solve disagrees. A
        # delayed path gear change still takes the planned transition branch.
        motion = self.motion_direction
        if motion is not None and motion != queued_motion:
            motion = 0
        output = self.chassis.control(a, delta, gear, self.x0[3], self.u0[0],
                                      self.speed_limit, self.hold_goal, motion_direction=motion,
                                      actual_gear=self.rows[-1].get("actual_gear"))
        control = self.carla.VehicleControl(throttle=output["throttle"], brake=output["brake"],
                                            steer=output["steer"], gear=output["gear"],
                                            reverse=output["gear"] < 0, manual_gear_shift=True)
        self.actor.apply_control(control)
        start = perf_counter_ns()
        frame = self.world.tick()
        tick_rpc_ms = (perf_counter_ns() - start) * 1e-6
        if frame != self.rows[-1]["frame"] + 1:
            raise RuntimeError("A physical frame was skipped, check that only one client calls world.tick()")
        self._sample(t_ros, frame, dict(command_a_mps2=float(a_ctrl), command_delta_rad=float(delta_ctrl),
                                       queued_a_mps2=a, queued_delta_rad=delta, queued_gear=gear,
                                       queued_mpc_motion_direction=queued_motion,
                                       applied_mpc_motion_direction=motion,
                                       command_generated_tick=queued_tick, tick_rpc_ms=tick_rpc_ms, **output))
        self.u0[0] = self.meas_a()
        self.rows[-1]["actual_acceleration_mps2"] = float(self.u0[0])
        self.rows[-1]["speed_tracking_error_mps"] = float(self.x0[3] - output["speed_ref_mps"])
        self.rows[-1]["steer_tracking_error_rad"] = float(self.u0[1] - delta)
        self.rows[-1]["actual_gear"] = int(self.actor.get_control().gear)

    def meas_x0(self):
        return np.r_[self.x0, self.u0[1], 0.]

    def meas_a(self):
        return (self.x0[3] - self.x0_prev[3]) / DT

    def annotate(self, planner, path):
        self.requested_gear = 1 if path.is_segment_forward() else -1
        theta = float(planner.x0[planner.theta_idx])
        end = path.ego_data.segment_end_idx
        dist_to_switch = None
        switch_progress_gap = None
        self.speed_limit = np.inf
        self.hold_goal = False
        self.motion_direction = None
        if end < len(path.s):
            switch_progress_gap = max(0., float(path.s[end]) - theta)
            dist_to_switch = float(np.hypot(self.x0[0] - path.x[end],
                                            self.x0[1] - path.y[end]))
            # Slow below the existing 0.1 m/s switch threshold before the
            # cusp. The planner still decides when the gear may change.
            self.speed_limit = np.sqrt(.075 ** 2 + .9 * max(0., switch_progress_gap - .22))
        elif planner.goal_state is not None:
            gx, gy, yaw = planner.goal_state[:3]
            dx, dy = self.x0[0] - gx, self.x0[1] - gy
            longitudinal = np.cos(yaw) * dx + np.sin(yaw) * dy
            lateral = -np.sin(yaw) * dx + np.cos(yaw) * dy
            self.hold_goal = (abs(longitudinal) < .035 and abs(lateral) < .035
                              and abs(wrap_pi(self.x0[2] - yaw)) < np.deg2rad(1.5)
                              and abs(self.x0[3]) < .05)
            if np.hypot(dx, dy) <= DOCKING_CORRECTION_RADIUS_M:
                self.motion_direction = 0
                if planner.status == 0:
                    threshold = DOCKING_MOTION_THRESHOLD_MPS
                    if self.chassis.stopped_for_correction(self.x0[3]):
                        threshold = STOPPED_DOCKING_MOTION_THRESHOLD_MPS
                    self.motion_direction = terminal_motion_direction(
                        planner.trajX[planner.v_idx, 1:4], threshold)
        v_ref, a, delta, delta_rate = planner.get_controls()
        self.rows[-1].update(requested_gear=self.requested_gear, reference_id=int(path.path_id),
                             mpc_motion_direction=self.motion_direction,
                             theta_m=theta, distance_to_switch_m=dist_to_switch,
                             switch_progress_gap_m=switch_progress_gap,
                             chassis_speed_limit_mps=(float(self.speed_limit)
                                                      if np.isfinite(self.speed_limit) else None),
                             v_mpc_node0_mps=float(v_ref), a_mpc_mps2=float(a),
                             delta_mpc_rad=float(delta), delta_rate_mpc_rad_s=float(delta_rate),
                             vx_minus_mpc_reference_mps=float(self.x0[3] - v_ref),
                             acados_ms=1000 * float(planner.time_tot), status=int(planner.status))

    def close(self):
        self.sensor.stop()
        self.sensor.destroy()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Frozen source adapter anchor changed: {old}")
    return source.replace(old, new)


def adapted_run(module, method, build, hook=None, max_ticks=None):
    """Instrument entrypoint I/O in memory. Frozen objective and planner logic are reused verbatim."""
    source = getsource(module.run)
    if method in ("obca", "reactive"):
        source = replace_once(source, "HERE/'build'/'obca_angle_trust_qp1'", "EXTERNAL_BUILD")
        anchor = "        _,acc,steer,_=planner.get_controls()"
        annotation = "OBSERVE(plant,planner,path)"
    else:
        source = replace_once(source, "out/'build'/f'planes_{count}'", "EXTERNAL_BUILD")
        if max_ticks is not None:
            source = replace_once(source, "range(1,round(TIMEOUT/DT)+1)",
                                  "range(1,MAX_TICKS+1)")
        anchor = "        _,acc,steer,_=cp.get_controls()"
        annotation = "OBSERVE(plant,cp,path)"
    if hook is not None:
        source = replace_once(source, anchor, f"        {annotation}\n{anchor}")
    scope = dict(vars(module), EXTERNAL_BUILD=build, OBSERVE=hook, MAX_TICKS=max_ticks)
    if method == "reactive":
        from trigger_wrapper import Reactive, save_diagnostics

        # Use the exact evaluated passive trigger and budget checks.
        scope.update(Recovery=Reactive, save_diagnostics=save_diagnostics)
        source = replace_once(source, "    print(case['id'],'settled'",
                              """    save_diagnostics(recovery, folder, result, "Reactive-Stitch")
    print(case['id'],'settled'""")
    exec(compile(source, str(module.__file__), "exec"), scope)
    return scope["run"]


@contextmanager
def plant_factory(native, factory):
    original = native.make_vehicle
    try:
        native.make_vehicle = factory
        yield
    finally:
        native.make_vehicle = original
