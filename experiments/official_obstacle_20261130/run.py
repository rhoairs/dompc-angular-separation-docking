"""Matched public track-6 closed loops with an optional obstacle half-plane."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
from acados_template import ACADOS_INFTY
from casadi import Function, MX, cos, sin, vertcat
from corridor_planning_lib.data_structures import GoalTolerance, Path as Reference
from dompc_rl import native

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXPORT=ROOT/"configs"/"track6"
OUT=HERE/"results"
DIMS=json.loads((EXPORT/"configuration.json").read_text())["controller_params"]["vehicle"]
FRONT,REAR,HALF=DIMS["lf"],DIMS["lb"],DIMS["width"]/2
CORNERS=np.array([[-REAR,-HALF],[FRONT,-HALF],[FRONT,HALF],[-REAR,HALF]])
DT=.01
DEADLINE=100.
BUFFER=.10


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def make_reference(params):
    d=np.load(EXPORT/"scenario.npz")
    s=d["s"]
    directions=np.arange(len(s))<300
    k=np.r_[np.zeros(50),np.full(50,.2),np.full(100,-.2),np.full(50,.2),np.zeros(50),
            np.full(100,-.2),np.full(100,.2),np.zeros(50),np.full(50,.2)]
    ref=Reference(s,d["x"],d["y"],d["phi"],k,directions,np.full(len(s),10.0),d["border_min"],d["border_max"])
    ref.prepare_path(params)
    ref.prepare_bounds()
    ref.set_relevant_idx()
    return ref,d["goal_pose"],np.array([d["x"][0],d["y"][0],d["phi"][0],0.,0.])


def augment(factory,count,use_tracking):
    def build():
        model,constraint,extra=factory()
        original_size=model.p.size1()
        if count:
            p=MX.sym("obstacle_support_plane",3*count)
            model.p_list=[*model.p_list,p]
        if use_tracking:
            target=MX.sym("local_guide",6)
            model.p_list=[*model.p_list,target]
            err=model.x[:5]-target[:5]
            yaw_distance=2*(1-cos(err[2]))
            model.local_guide_cost=target[5]*(3500*(err[0]**2+err[1]**2)+2600*yaw_distance
                                            +100*err[3]**2+50*err[4]**2)
        model.p=vertcat(*model.p_list)
        model.params.N_parameters=model.p.size1()
        x,y,phi=model.x[0],model.x[1],model.x[2]
        cs,sn=cos(phi),sin(phi)
        expressions=[]
        for j in range(count):
            a,b,limit=p[3*j],p[3*j+1],p[3*j+2]
            for i,(u,v) in enumerate(CORNERS):
                gap=limit-a*(x+u*cs-v*sn)-b*(y+u*sn+v*cs)
                name=f"cartesian_{j}_{i}"
                setattr(constraint.state.lower_bounds,name,np.zeros(1))
                setattr(constraint.state.upper_bounds,name,np.full(1,ACADOS_INFTY))
                expressions.append(gap)
        constraint.expr=vertcat(constraint.expr,*expressions)
        constraint.expr_e=vertcat(constraint.expr_e,*expressions)
        # Keep the official diagnostic/violation functions. They read the
        # extended vector but depend on the original entries only.
        for name,fn in vars(extra).items():
            assert fn.size1_in(fn.n_in()-1)==original_size
            args=[MX.sym(f"arg_{j}",*fn.size_in(j)) for j in range(fn.n_in()-1)]
            result=fn(*args,model.p[:original_size])
            setattr(extra,name,Function(name,[*args,model.p],[result]))
        return model,constraint,extra
    return build


class Planner(native.Planner):
    def __init__(self,schedule,warm,guide_strength):
        super().__init__("external","simulation")
        self.schedule=schedule
        self.warm=warm
        self.guide_strength=guide_strength
        self.guide_indices=self.param_setter.local_guide_idxs if guide_strength else None
        if schedule:
            self.indices=self.param_setter.obstacle_support_plane_idxs

    def prep_mpc(self,t):
        super().prep_mpc(t)
        initial_guess=None if self.warm is None else self.warm(self)
        if initial_guess is not None:
            states,inputs,guide=initial_guess
            for i,(q,u) in enumerate(zip(states[:-1],inputs)):
                self.solver.set(i,"x",q)
                self.solver.set(i,"u",u)
            self.solver.set(self.N,"x",states[-1])
        if not self.schedule and not self.guide_strength:
            return
        init=self.solve_count==0 or not np.any(self.trajX[3])
        poses=(self.init_trajX if init else self.trajX)[:5].T.copy()
        poses[0]=self.x0_dead_time[:5]
        if initial_guess is not None:
            poses=initial_guess[0][:,:5]
        self.current_planes=(self.schedule(poses,self).reshape(len(poses),-1,3) if self.schedule
                             else np.empty((len(poses),0,3)))
        for i,plane in enumerate(self.current_planes):
            row=self.param_setter.all_param[:,i].copy()
            if self.schedule:
                row[self.indices]=plane.ravel()
            if self.guide_strength:
                if initial_guess is None:
                    row[self.guide_indices]=0.
                else:
                    row[self.guide_indices]=np.r_[guide[i],self.guide_strength]
            self.param_setter.all_param[:,i]=row
            self.solver.set(i,"p",row)


def corners(poses):
    poses=np.atleast_2d(poses)
    cs,sn=np.cos(poses[:,2,None]),np.sin(poses[:,2,None])
    ux,uy=CORNERS.T
    return poses[:,None,:2]+np.stack((cs*ux-sn*uy,sn*ux+cs*uy),axis=-1)


def goal_errors(pose,goal):
    dx,dy=np.asarray(pose[:2])-goal[:2]
    c,s=np.cos(goal[2]),np.sin(goal[2])
    return (float(c*dx+s*dy),float(-s*dx+c*dy),float((pose[2]-goal[2]+np.pi)%(2*np.pi)-np.pi))


def run(job,case=None,actuator_limiter=False):
    folder=OUT/job
    folder.mkdir(parents=True,exist_ok=True)
    with_obstacle=case is not None and not case.get("warm_only") and not case.get("boundary_only")
    with_aisle=case is not None and case.get("include_rectangular_aisle",False)
    with_tube=case is not None and case.get("docking_tube",False)
    guide_strength=0. if case is None else case.get("guide_strength",0.)
    actuator_limiter=actuator_limiter or (case is not None and case.get("rate_limited_execution",False))
    backend=(("tube_obstacle" if with_obstacle else "tube_only") if with_tube else
                            "aisle_obstacle" if with_aisle and with_obstacle else
                            "aisle_only" if with_aisle else "cartesian" if with_obstacle else "original")
    native.EXP=HERE/"native"/(backend+("_tracking" if guide_strength else ""))
    schedule=None
    warm=None
    if case and case.get("warm_start"):
        from warm_start import load_warm_start
        warm=load_warm_start(case)
    obstacle=None
    if with_obstacle:
        from schedule import load_schedule
        obstacle=load_schedule(case)
        schedule=obstacle
    count=int(with_obstacle)
    if with_aisle:
        from aisle import COUNT,chart
        aisle_schedule=chart(case.get("witness_id",case["id"]))
        count+=COUNT
        def schedule(q,planner):
            a=aisle_schedule(q,planner)
            if obstacle is None:
                return a
            return np.concatenate([obstacle(q,planner)[:,None,:],a],axis=1)
    if with_tube:
        from aisle import docking_tube
        tube=docking_tube(case.get("witness_id",case["id"]),case.get("tube_half_gap",.23))
        prior_schedule=schedule
        count+=2
        def schedule(q,planner):
            base=prior_schedule(q,planner).reshape(len(q),-1,3)
            return np.concatenate([base,tube(q,planner)],axis=1)
    if count or guide_strength:
        native.original_model=augment(native.original_model,count,bool(guide_strength))
    if guide_strength:
        from tracking_cost import with_guide_cost
        native.original_solver=with_guide_cost(native.original_solver)
    planner=Planner(schedule,warm,guide_strength)
    assert planner.N==70 and planner.Tf==7
    ref,goal,init=make_reference(planner.params)
    plant,_=native.make_vehicle(init,prefix=False)
    assert plant.vehicle_params.wb==DIMS["wb"]
    controls=np.zeros(2)
    errors=goal_errors(init,goal)
    rows=[dict(t=0.,x=init[0],y=init[1],phi=init[2],v=0.,a=0.,delta=0.,next_a=0.,next_delta=0.,
               theta=0.,theta_f=0.,status=0,plan_ms=0.,solver_ms=0.,pred_ineq=0.,pred_obstacle_gap=None,
               forward=1,lat_err=errors[1],long_err=errors[0],yaw_err=errors[2])]
    hold=0
    settled=None
    started=time.monotonic()
    for step in range(1,round(DEADLINE/DT)+1):
        t=step*DT
        plant.integrate(*map(float,controls),t,False,False)
        x,y,phi,v=map(float,plant.x0)
        a,delta=map(float,plant.u0)
        planner.plan(ref,goal,False,GoalTolerance(.05,.05,2.),plant.meas_x0().copy(),[],t,DT,
                     step==1,True,-1 if v<0 else 1)
        if not np.isfinite(np.r_[plant.x0,planner.trajX.ravel(),planner.trajU.ravel()]).all():
            break
        _,next_a,next_delta,_=planner.get_controls()
        if actuator_limiter:
            next_delta=float(np.clip(next_delta,controls[1]-DT,controls[1]+DT))
        controls[:]=next_a,next_delta
        errors=goal_errors(plant.x0,goal)
        ok=abs(errors[0])<.05 and abs(errors[1])<.05 and abs(errors[2])<math.radians(2.) and abs(v)<.05
        hold=hold+1 if ok else 0
        gap=None
        if schedule:
            p=planner.current_planes[1:]
            g=p[:,:,2,None]-np.einsum("nki,npi->nkp",p[:,:,:2],corners(planner.trajX[:3,1:].T))
            gap=float(g.min())
        rows.append(dict(t=t,x=x,y=y,phi=phi,v=v,a=a,delta=delta,next_a=float(next_a),next_delta=float(next_delta),
                         theta=float(planner.x0[5]),theta_f=float(planner.references.theta_f),status=int(planner.status),
                         plan_ms=1000*float(planner.t_plan),solver_ms=1000*float(planner.time_tot),
                         pred_ineq=float(np.ravel(planner.residuals)[2]),pred_obstacle_gap=gap,
                         forward=int(ref.is_segment_forward()),lat_err=errors[1],long_err=errors[0],yaw_err=errors[2]))
        if step%500==0:
            print(job,t,round(x,3),round(y,3),round(v,3),round(errors[0],3),hold,flush=True)
        if hold>=301:
            settled=t
            break
    with (folder/"trajectory.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    status=[q["status"] for q in rows[1:]]
    outcome=dict(settled_time_s=settled,elapsed_time_s=rows[-1]["t"],compute_wall_s=time.monotonic()-started,
                 reached_tolerance=settled is not None,final_error=list(errors),final_speed_m_s=rows[-1]["v"],
                 status_counts={str(k):status.count(k) for k in sorted(set(status))},
                 max_residual_ineq=float(max(q["pred_ineq"] for q in rows)),
                 min_pred_obstacle_gap_m=min((q["pred_obstacle_gap"] for q in rows if q["pred_obstacle_gap"] is not None),default=None),
                 solver_p95_ms=float(np.quantile([q["solver_ms"] for q in rows[1:]],.95)),
                 plan_p95_ms=float(np.quantile([q["plan_ms"] for q in rows[1:]],.95)),
                 reference_goal=goal.tolist(),
                 original_end_speed_unchanged=True,matched_warm_start=warm is not None,guide_strength=guide_strength,
                 rate_limited_execution=actuator_limiter,dt_s=DT,
                 solver_horizon_s=planner.Tf,solver_intervals=planner.N)
    dump(folder/"run.json",outcome)
    print(outcome,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--case",type=Path)
    p.add_argument("--actuator-limiter",action="store_true")
    a=p.parse_args()
    run(a.job,json.loads(a.case.read_text()) if a.case else None,a.actuator_limiter)
