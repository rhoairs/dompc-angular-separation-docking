"""Official solver/plant, isolated code generation, and explicit clock adaptation."""
from contextlib import contextmanager
import copy
import fcntl
import os
import sys
import time
import numpy as np
from casadi import Function, vertcat
from .config import EXP, ROOT

sys.path.insert(0, str(ROOT/'workspace/ros2/scripts'))
import corridor_planning_lib.corridor_planner as cm
from corridor_planning_lib.params import (Params, SolverParams, VehicleParams,
                                        PlanningModeParameters, GeneralParameters)
from sim_vehicle import SimVehicle
from corridor_planning_lib.mpc.ocp_settings import get_solver as original_solver
from corridor_planning_lib.mpc.ocp_settings import get_bicycle_model as original_model
from corridor_planning_lib.mpc.integrator_settings import get_integrator as original_integrator
import corridor_planning_lib.mpc.real_vehicle_settings as real_module
import sim_vehicle as vehicle_module

_real_integrator = real_module.get_real_integrator
_process_mode = None


@contextmanager
def build_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    with (path/'.build.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            os.chdir(path)
            yield
        finally:
            os.chdir(previous)
            fcntl.flock(f, fcntl.LOCK_UN)


class QuietLogger:
    def __init__(self):
        self.messages = []

    def info(self, msg, *args, **kwargs):
        pass

    def warning(self, msg, *args, **kwargs):
        self.messages.append(('warning', str(msg)))

    def error(self, msg, *args, **kwargs):
        self.messages.append(('error', str(msg)))

    def debug(self, msg, *args, **kwargs):
        pass


class SolveRecorder:
    def __init__(self, solver):
        self.solver,self.status = solver,0

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def solve(self):
        self.status = int(self.solver.solve())
        return self.status

    def get_status(self):
        return self.status


def configure_native(mode):
    """Cython extension names are shared: use one model mode per OS process."""
    global _process_mode
    if _process_mode is not None and _process_mode != mode:
        raise RuntimeError('Run external and ocp_gate backends in separate processes')
    _process_mode = mode
    if mode == 'ocp_gate':
        from . import historical_gate_solver as gate
        model_factory, solver_factory = gate.get_gate_model, gate.get_solver
    elif mode == 'external':
        model_factory, solver_factory = original_model, original_solver
    else:
        raise ValueError(mode)
    def solver(model, constraint):
        with build_directory(EXP/'native'/mode/'ocp'):
            return solver_factory(model, constraint)
    def integrator(model):
        with build_directory(EXP/'native'/'integrator'):
            return original_integrator(model)
    def real_integrator(model):
        with build_directory(EXP/'native'/'real'):
            return _real_integrator(model)
    cm.get_bicycle_model, cm.get_solver, cm.get_integrator = model_factory, solver, integrator
    vehicle_module.get_real_integrator = real_integrator


class Planner(cm.CorridorPlanner):
    def __init__(self, mode='external', clock='simulation'):
        configure_native(mode)
        super().__init__(QuietLogger(), .01)
        self.solver = SolveRecorder(self.solver)
        # Official Params has mutable default arguments; isolate every episode.
        self.params = Params(VehicleParams(), SolverParams(), PlanningModeParameters(), GeneralParameters())
        self.mode_name, self.clock = mode, clock
        self.refresh_events = []
        self.last_parameter_t = -1e6
        self.last_violation_t = 0.
        self.A_pose = None
        self.solve_count = 0
        self.status = 0
        self.term_used = None
        self.pending_parameters = np.array([10., 1., 100.])
        expr = vertcat(self.model.params.q_eff, self.model.params.r_eff,
                       self.model.params.q_frenet_eff, self.model.params.bound_dist_eff,
                       self.model.params.q_right_eff, self.model.params.q_frenet_N_eff)
        self.weights_one = Function('weights_one', [self.model.x,self.model.p], [expr])
        self.weights_all = self.weights_one.map(self.N+1)
        self.hard_all = Function('hard_all', [self.model.x,self.model.u,self.model.p], [self.constraint.expr]).map(self.N)
        self.hard_end = Function('hard_end', [self.model.x,self.model.p], [self.constraint.expr_e])

    def set_parameters(self, values):
        self.pending_parameters = np.asarray(values, float).copy()

    def apply_pending(self):
        b,a,r = self.pending_parameters
        s = self.params.solver
        s.sig_center = s.ego_sig_center = float(b)
        s.sig_steepness = s.ego_sig_steepness = float(a)
        for key in ('r', 'r_e', 'r_goal'):
            vector = list(getattr(s, key)); vector[1] = float(r); setattr(s, key, vector)

    def blend_weight_by_ego(self, *args):
        result = super().blend_weight_by_ego(*args)
        self.term_used = {'t':float(self.t_ros4vis), 'remaining':float(self.get_theta_dist_to_path_end()),
                          'beta':self.params.solver.ego_sig_center,'alpha':self.params.solver.ego_sig_steepness,
                          'sigma':float(result[0]/1e4)}
        return result

    def set_params(self, x0):
        if self.clock == 'simulation':
            due = self.do_set_params or self.t_ros4vis-self.last_parameter_t >= self.params.delta_t_set_params-1e-9
            if not due:
                return
            self.do_set_params = True  # call the unchanged official parameter assignment
        elif self.clock == 'wall':
            due = self.do_set_params or time.perf_counter()-self.params.t_params_set > self.params.delta_t_set_params
            if not due:
                return
        else:
            raise ValueError(self.clock)
        self.apply_pending()
        if self.mode_name == 'ocp_gate':
            if self.A_pose is None:
                raise ValueError('ocp_gate requires an A pose; no silent constraint removal')
            for key,value in zip(('gate_x','gate_y','gate_phi'), self.A_pose):
                self.param_setter.set(key,float(value))
        super().set_params(x0)
        self.last_parameter_t = float(self.t_ros4vis)
        self.refresh_events.append({'tick':round(self.t_ros4vis/.01),'t':float(self.t_ros4vis),
                                    'parameters':self.pending_parameters.tolist(), 'term':copy.deepcopy(self.term_used)})

    def check_sim_data(self, t_ros):
        if self.clock == 'wall':
            return super().check_sim_data(t_ros)
        # Keep the author's violation checker and its reinitialization effect.
        if t_ros-self.last_violation_t >= self.delta_t-1e-9:
            self.last_violation_t = t_ros
            self.violation_checker.update(self.trajX,self.trajU,self.param_setter,self.extra_vals)
            if self.violation_checker.are_constraints_violated():
                self.do_reinit = True
        self.rec_sim_data(t_ros)

    def run_mpc(self):
        super().run_mpc()
        self.solve_count += 1
        self.status = int(self.solver.get_status()) if hasattr(self.solver,'get_status') else int(self.optimizer_error)


def make_vehicle(initial, prefix=True):
    """No solver warm-up. Original plant replays a feasible one-second prefix."""
    initial = np.asarray(initial,float)
    v,delta = initial[3:]
    T = 1. if prefix else 0.
    omega = v*np.tan(delta)/2.875
    ph0 = initial[2]-omega*T
    if abs(omega)<1e-10:
        pre = np.array([initial[0]-v*T*np.cos(initial[2]),initial[1]-v*T*np.sin(initial[2]),ph0,v])
    else:
        pre = np.array([initial[0]-v/omega*(np.sin(initial[2])-np.sin(ph0)),
                        initial[1]+v/omega*(np.cos(initial[2])-np.cos(ph0)),ph0,v])
    vehicle = SimVehicle(pre,4,2,.01)
    vehicle.u0[1] = delta
    vehicle.delta_shift.clear();vehicle.delta_shift.extend([delta]*18)
    rows = [[-T,*vehicle.x0,*vehicle.u0]]
    for i in range(round(T/.01)):
        vehicle.integrate(0.,float(delta),-T+(i+1)*.01,False,False)
        rows.append([-T+(i+1)*.01,*vehicle.x0,*vehicle.u0])
    if np.max(np.abs(vehicle.x0-initial[:4]))>1e-8:
        raise AssertionError('Prefix endpoint mismatch')
    return vehicle, np.array(rows)
