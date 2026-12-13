"""Numerical-option ablations of the original 189-status-4 closed loop."""
import argparse
import ctypes
import inspect
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
SOURCE=HERE.parent/"official_obstacle_20261130"
sys.path.insert(0,str(SOURCE))
import run as bench
from layout import audit, vertices_for_rows
from witness import physical_metrics

BASE_CASE=SOURCE/"results"/"cases"/"outside_01_refit_rate_only.json"
COMMON=dict(qp_solver="PARTIAL_CONDENSING_HPIPM",qp_solver_iter_max=100)
ROBUST=dict(hpipm_mode="ROBUST")
SQP=dict(nlp_solver_type="SQP",nlp_solver_max_iter=5,levenberg_marquardt=1e-2)
ARMS={
   "baseline": ({},1.),
   "baseline_controls": ({},1.),
   "robust_rti_damped": (dict(ROBUST,levenberg_marquardt=.01,step_length=.85),1.),
   "robust_rti_damped_scaled": (dict(ROBUST,levenberg_marquardt=.01,step_length=.85),.01),
   "robust_rti": (ROBUST,1.),
   "scaled_rti": ({},.01),
   "sqp_project_unscaled": (dict(**ROBUST,**SQP,regularize_method="PROJECT"),1.),
   "sqp_project_scaled": (dict(**ROBUST,**SQP,regularize_method="PROJECT"),.01),
   "sqp_convexify_scaled": (dict(**ROBUST,**SQP,regularize_method="CONVEXIFY"),.01),
   "sqp_merit_scaled": (dict(**ROBUST,**SQP,regularize_method="PROJECT",globalization="MERIT_BACKTRACKING"),.01),
}
HPIPM={0:"SUCCESS",1:"MAX_ITER",2:"MIN_STEP",3:"NAN_SOL",4:"INCONS_EQ"}


def build_factory(factory,overrides,scale):
    source=inspect.getsource(factory)
    changes={
        "ocp.model.cost_expr_ext_cost = cost_x + cost_u":
            f"ocp.model.cost_expr_ext_cost = {scale!r}*(cost_x + cost_u)",
        "ocp.model.cost_expr_ext_cost_e = cost_x + cost_x_N":
            f"ocp.model.cost_expr_ext_cost_e = {scale!r}*(cost_x + cost_x_N)",
        '    json_filename: str = "acados_" + suffix + ".json"':
            '    apply_options(ocp)\n    json_filename: str = "acados_" + suffix + ".json"',
    }
    for old,new in changes.items():
        assert source.count(old)==1
        source=source.replace(old,new)

    def apply(ocp):
        assert all(np.size(getattr(ocp.constraints,k))==0 for k in ("idxsh","idxsh_0","idxsh_e","idxsbx"))
        for k,v in (COMMON|overrides).items():
            setattr(ocp.solver_options,k,v)

    namespace=factory.__globals__.copy()
    namespace.update(USE_CYTHON=False,apply_options=apply)
    exec(compile(source,"<audited official OCP factory>","exec"),namespace)
    return namespace[factory.__name__]


def raw_qp_stats(solver):
    """Read the underlying HPIPM status via acados 0.4.4's C API."""
    getter=ctypes.CDLL("/opt/acados/lib/libacados.so").ocp_nlp_get
    getter.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_void_p]
    getter.restype=None
    result=[]
    for key in (b"qp_status",b"qp_iter"):
        value=ctypes.c_int(-1)
        getter(solver.nlp_solver,key,ctypes.byref(value))
        result.append(value.value)
    return result


def first_step(solver_owner):
    """With the actual one-stage ERK, x/y/yaw at node 1 are input-independent."""
    q=solver_owner.x0_dead_time.copy()
    wb=solver_owner.params.vehicle.wb
    q[:3]+=0.1*q[3]*np.array([np.cos(q[2]),np.sin(q[2]),np.tan(q[4])/wb])
    p=solver_owner.current_planes[1]
    h=p[:,2,None]-p[:,:2]@bench.corners(q)[0].T
    j,i=np.unravel_index(np.argmin(h),h.shape)
    return float(h[j,i]),int(j),int(i)


def array_values(a):
    return [float(x) if np.isfinite(x) else None for x in np.ravel(a)]


def qp_export(solver,owner,target):
    getter=solver.get_from_qp_in
    sections={k:[] for k in ("A","B","b","C","D","lg","ug","lbx0","ubx0")}
    for j in range(owner.N+1):
        for field in ("C","D","lg","ug"):
            sections[field].append(getter(j,field))
        if j<owner.N:
            for field in ("A","B","b"):
                sections[field].append(getter(j,field))
    packed={field:np.stack(sections[field]) for field in ("A","B","b")}
    for field in ("C","D","lg","ug"):
        for j,v in enumerate(sections[field]):
            packed[f"{field}_{j}"]=v
    packed.update(lbx0=getter(0,"lbx"),ubx0=getter(0,"ubx"),
                  x0_dead_time=owner.x0_dead_time.copy(),
                  parameter_base=owner.param_setter.all_param[:,0].copy(),
                  stage_planes=owner.current_planes.copy(),
                  last_x=np.stack([solver.get(j,"x") for j in range(owner.N+1)]),
                  last_u=np.stack([solver.get(j,"u") for j in range(owner.N)]))
    np.savez_compressed(target,**packed)


def run(arm,stop_after=None):
    options,scale=ARMS[arm]
    folder=OUT/arm
    folder.mkdir(parents=True,exist_ok=True)
    snapshots=folder/"qp"
    snapshots.mkdir(exist_ok=True)
    bench.HERE=HERE/"builds"/arm
    bench.OUT=OUT
    bench.native.original_solver=build_factory(bench.native.original_solver,options,scale)
    if stop_after:
        bench.DEADLINE=stop_after
    should_save=arm=="baseline"
    previous=folder/"failures.jsonl"
    audit_file=previous.open("w",buffering=1)
    every= (folder/"every_solve.jsonl").open("w",buffering=1)

    class Inspect(bench.Planner):
        def run_mpc(self):
            solver=self.solver.solver
            tick=int(round(self.t_ros4vis/bench.DT))
            stats=dict(tick=tick,time_s=tick*bench.DT)

            def observed_solve():
                status=int(solver.solve())
                self.solver.status=status
                if status==4:
                    hpipm,iters=raw_qp_stats(solver)
                    gap,plane,corner=first_step(self)
                    stats.update(hpipm_status=hpipm,hpipm_label=HPIPM.get(hpipm,"UNKNOWN"),hpipm_iterations=iters,
                                 min_exact_node1_halfplane_slack_m=gap,exact_node1_plane=plane,exact_node1_corner=corner)
                    if should_save:
                        qp_export(solver,self,snapshots/f"{tick:05d}.npz")
                elif arm=="baseline_controls" and tick in (1,5,10):
                    qp_export(solver,self,snapshots/f"{tick:05d}.npz")
                return status

            # Acados RTI's get_residuals() rebuilds the QP buffers.
            # Intercept the return from solve() before the official residual call.
            self.solver.solve=observed_solve
            try:
                super().run_mpc()
            finally:
                del self.solver.solve
            stats.update(acados_status=self.status,residuals=array_values(self.residuals))
            if self.status==4:
                audit_file.write(json.dumps(stats,allow_nan=False)+"\n")
                print(arm,stats,flush=True)
            every.write(json.dumps(stats,allow_nan=False)+"\n")

    bench.Planner=Inspect
    bench.run(arm,json.loads(BASE_CASE.read_text()))
    audit_file.close()
    every.close()
    trajectory=np.genfromtxt(folder/"trajectory.csv",delimiter=",",names=True)
    if arm=="baseline_controls":
        return
    spatial=audit(trajectory["t"],vertices_for_rows(trajectory),trajectory["forward"]<.5,json.loads(BASE_CASE.read_text())["verts"])
    act=physical_metrics(trajectory["v"],trajectory["a"],trajectory["delta"])
    run_cfg=json.loads((folder/"run.json").read_text())
    passed=run_cfg["reached_tolerance"] and act["physical_limit_count"]==0 and all(
        s["continuous_interp_lower_bound_m"]>0 for s in spatial.values())
    ocp_path=bench.HERE/"native"/"aisle_obstacle"/"native"/"external"/"ocp"/"acados_ocp.json"
    used=json.loads(ocp_path.read_text())
    keep=["qp_solver","qp_solver_iter_max","hpipm_mode","nlp_solver_type","nlp_solver_max_iter",
          "regularize_method","levenberg_marquardt","globalization","step_length","qp_solver_cond_N","tf","N_horizon"]
    out=dict(cost_scale=scale,solver_options={k:used["solver_options"].get(k) for k in keep},
             qp_dimensions={k:v for k,v in used["dims"].items() if k.startswith(("nb","ns","nh"))},
             **spatial,**act,passed=passed,**run_cfg)
    bench.dump(folder/"audited_run.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    p.add_argument("--deadline",type=float)
    a=p.parse_args()
    run(a.arm,a.deadline)
