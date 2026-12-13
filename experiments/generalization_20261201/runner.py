"""Run either the official or the event-driven controller on a frozen case."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np

from geometry import Aisle, Collision, ConservativePlanes, GEOMETRY, HERE, bench, map_data
from hybrid import HybridAStar, advance

sys.path.insert(0,str(HERE.parent/'topology_warm_start_20261201'))
from closed_loop import resample
from witness import physical_metrics

DT=.01
MARGIN=.11
TIMEOUT=100.
OFFICIAL_SOLVER=bench.native.original_solver
OFFICIAL_MODEL=bench.native.original_model


def splice_reference(path,route,planner):
    """Expose the online local route, including any cusp, to the native objective."""
    i=max(path.ego_data.segment_start_idx+2,path.ego_data.ego_idx-5)
    step=planner.res
    s=np.arange(np.ceil(route[-1,5]/step)+1)*step
    q=np.column_stack([np.interp(s,route[:,5],route[:,k]) for k in (0,1,2,4)])
    gear=route[np.clip(np.searchsorted(route[:,5],s,side='right')-1,0,len(route)-1),3]
    limit=np.maximum(1.1,abs(planner.x0_dead_time[3])+.12-.65*s)
    result=bench.Reference(np.r_[path.s[:i],path.s[i]+s],np.r_[path.x[:i],q[:,0]],np.r_[path.y[:i],q[:,1]],
                           np.r_[path.phi[:i],q[:,2]],np.r_[path.kappa[:i],np.tan(q[:,3])*gear/GEOMETRY[3]],
                           np.r_[path.directions[:i],gear>0],np.r_[path.v_max[:i],limit],
                           np.r_[path.border_min[:i],np.full(len(s),path.border_min[i])],
                           np.r_[path.border_max[:i],np.full(len(s),path.border_max[i])],path_id=path.path_id+1)
    result.prepare_path(planner.params); result.prepare_bounds()
    result.ego_data.ego_idx=result.ego_data.max_ego_idx=i
    result.set_relevant_idx()
    return result


def solver_factory(original, augmented_count):
    source=inspect.getsource(original)
    line='    json_filename: str = "acados_" + suffix + ".json"'
    assert source.count(line)==1
    source=source.replace(line,'    add_slack(ocp)\n'+line)
    line='        ocp_solver = AcadosOcpSolver(ocp, json_file=json_filename)'
    assert source.count(line)==1
    source=source.replace(line,'''        exists = Path(json_filename).exists() and Path(ocp.code_export_directory, 'libacados_ocp_solver_ocp_bicycle.so').exists()
        ocp_solver = AcadosOcpSolver(ocp, json_file=json_filename, generate=not exists, build=not exists)''')

    def add_slack(ocp):
        if not augmented_count:
            return
        count=4*augmented_count
        for suffix, bounds in (('',ocp.constraints.lh),('_e',ocp.constraints.lh_e)):
            setattr(ocp.constraints,'idxsh'+suffix,np.arange(len(bounds)-count,len(bounds)))
            for name,weight in (('zl',1e5),('zu',1e5),('Zl',2e5),('Zu',2e5)):
                setattr(ocp.cost,name+suffix,np.full(count,weight))

    scope=dict(original.__globals__,USE_CYTHON=False,add_slack=add_slack,Path=Path)
    exec(compile(source,'<shared official OCP factory>','exec'),scope)
    return scope[original.__name__]


class Events:
    def __init__(self, collision, goal):
        self.collision=collision
        self.goal=goal
        self.search=HybridAStar(collision.boxes,collision.walls[:,collision.switch:],GEOMETRY)
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.pending=None
        self.route=None
        self.events=[]
        self.injections=[]
        self.covered=set()
        self.last_request=-np.inf
        self.quiet=0.
        self.reseed=False

    def warm_kernel(self):
        self.search.solve(self.goal,self.goal,.1)

    def terminal_entry_is_blocked(self, gear):
        # Test the final approach over a rear-overhang length. A blockage further
        # upstream is a reason to bend the incoming leg, not to change gears.
        poses=np.array([advance(*self.goal,0.,-gear*d) for d in np.linspace(0.,GEOMETRY[1],9)])
        return bool(self.collision.sat(poses).min()<.02)

    def find(self, state, gear, event):
        started=time.perf_counter_ns()
        expanded=0
        route=None
        # A blocked straight entry gets a candidate cusp on the other side of the goal.
        flip=self.terminal_entry_is_blocked(gear)
        choices=[(-gear if flip else None,False,40.)]
        # Preserve the original gear when its goal entry is open and the present prediction
        # already reaches the goal. A late, gratuitous cusp can interrupt the settling phase.
        may_switch=flip
        if may_switch:
            choices.append((None,True,12.))
        for final, switch, quota in choices:
            remaining=min(quota,44.-(time.perf_counter_ns()-started)*1e-6)
            if remaining<.5:
                break
            route,n=self.search.solve(state,self.goal,remaining,terminal_gear=final,allow_switch=switch,gear=gear)
            expanded+=n
            if (route is not None and np.count_nonzero(np.diff(route[:,3]))<=1
                    and self.collision.sat(route[:,:3]).min()>=.02-1e-8):
                break
            route=None
        delta=(time.perf_counter_ns()-started)*1e-6
        if delta>50.:
            route=None
        event.update(found=route is not None,search_ms=delta,expanded=expanded)
        return route,event

    def update(self, cp, pose, predicted, sat, t, final, done):
        self.quiet=self.quiet+DT if abs(pose[3])<.05 and not done else 0.
        if self.pending is not None:
            if not self.pending.done(): return
            route,event=self.pending.result()
            self.pending=None
            event['available_s']=t
            self.events.append(event)
            if route is not None:
                unnecessary=event['prediction_reaches_goal'] and event['reasons']==['actual_stagnation'] and self.route is not None
                if unnecessary:
                    event['injection_skipped']='existing_prediction_reaches_goal'
                    return
                self.route=route
                self.reseed=True
                self.covered.update(event['obstacles'])
            return
        if done or t-self.last_request<1.5:
            return
        near=np.flatnonzero(sat.min(axis=0)<.15)
        new=[int(i) for i in near if i not in self.covered]
        dx,dy,h=bench.goal_errors(predicted[-1],self.goal)
        forecast=(np.hypot(dx,dy)>.30 or abs(h)>np.deg2rad(5.)) and np.max(abs(predicted[-10:,3]))<.05
        reasons=[]
        if new: reasons.append('predicted_clearance')
        # Native gear-change stops are intentional. Stagnation recovery applies to the final task segment.
        if final and forecast: reasons.append('predicted_stagnation')
        if final and self.quiet>=1.-1e-9: reasons.append('actual_stagnation')
        if not reasons: return
        state=cp.x0_dead_time.copy()
        distances=np.linalg.norm(self.collision.boxes.mean(axis=1)-state[:2],axis=1)
        event=dict(trigger_s=t,reasons=reasons,obstacles=new,obstacle_distance_m=float(distances.min()),
                   min_predicted_sat_m=float(sat.min()),speed_mps=float(pose[3]),
                   prediction_reaches_goal=bool(abs(dx)<.05 and abs(dy)<.05 and abs(h)<np.deg2rad(2.)),
                   last_prediction_speed_mps=float(np.max(abs(predicted[-10:,3]))))
        self.last_request=t
        self.pending=self.pool.submit(self.find,state,1 if cp.path.is_segment_forward() else -1,event)


def run(case, arm, out):
    folder=out/case['id']/arm
    folder.mkdir(parents=True,exist_ok=True)
    m=map_data(case)
    g=np.array(case['goal'])
    collision=Collision(case['obstacles'],m)
    general=arm=='general'
    events=Events(collision,g) if general else None
    planes=ConservativePlanes(collision.boxes) if general else None
    aisle=Aisle(collision.walls[:,collision.switch:]) if general else None
    count=len(collision.boxes)+8 if general else 0
    bench.native.EXP=out/'build'/f'planes_{count}'
    bench.native.original_solver=solver_factory(OFFICIAL_SOLVER,count)
    bench.native.original_model=OFFICIAL_MODEL
    if general:
        bench.native.original_model=bench.augment(OFFICIAL_MODEL,count,False)
        events.warm_kernel()

    class Planner(bench.native.Planner):
        def __init__(self):
            super().__init__('external','simulation')
            self.last_gear=None

        def prep_mpc(self, t):
            super().prep_mpc(t)
            if not general: return
            forward=bool(self.path.is_segment_forward())
            reset=events.reseed or forward!=self.last_gear or self.solve_count==0
            shifted=np.array(self.trajX.T,copy=True)
            shifted[:-1]=.9*shifted[:-1]+.1*shifted[1:]
            shifted[0]=self.x0_dead_time
            if self.solve_count==0:
                shifted=self.solver.solver.get_flat('x').reshape(self.N+1,-1)
                shifted[0]=self.x0_dead_time
            if events.reseed and events.route is not None:
                xi,ui=resample(events.route,self.x0_dead_time,forward,self.N,self.references.theta_f+self.res)
                self.solver.solver.set_flat('x',xi.ravel())
                self.solver.solver.set_flat('u',ui.ravel())
                shifted=xi
                events.injections.append(dict(time_s=t,reference_id=self.path.path_id))
                events.reseed=False
            obstacle_planes=planes.select(shifted[:,:3],reset)
            road=np.zeros((self.N+1,8,3)); road[:,:,2]=1.
            if self.path.path_id!=42 or self.path.ego_data.segment_start_idx>=collision.switch:
                road=aisle.select(shifted[:,:3])
            selected=np.concatenate((obstacle_planes,road),axis=1)
            selected[...,2]-=MARGIN*np.linalg.norm(selected[...,:2],axis=-1)
            p=self.param_setter.all_param
            p[self.param_setter.obstacle_support_plane_idxs,:]=selected.reshape(self.N+1,-1).T
            self.solver.solver.set_flat('p',np.ascontiguousarray(p.T).ravel())
            self.last_gear=forward

        def project_goal_pose_on_path(self):
            if self.path.path_id!=42:
                return self.path.goal_index
            return super().project_goal_pose_on_path()

    cp=Planner()
    path=bench.Reference(m['s'],m['x'].copy(),m['y'].copy(),m['phi'].copy(),m['kappa'],m['directions'],
                        np.full_like(m['s'],10.),m['lo'],m['hi'])
    path.prepare_path(cp.params); path.prepare_bounds(); path.set_relevant_idx()
    initial=np.array([m['x'][0],m['y'][0],m['phi'][0],0.,0.])
    plant,_=bench.native.make_vehicle(initial,prefix=False)
    u=np.zeros(2)
    tolerance=bench.GoalTolerance(.05,.05,2.)
    previous=False
    switched=[]
    status=Counter(); rows=[]; hold=0; stop=None
    starts=time.perf_counter_ns()
    rows.append([0.,*initial[:4],0.,0.,0.,0,0.,1.,False])
    previous_route=None
    for step in range(1,round(TIMEOUT/DT)+1):
        t=step*DT
        plant.integrate(*u,t,False,False)
        pose=plant.x0.copy()
        if general and events.route is not previous_route:
            previous_route=events.route
            if events.route is not None:
                path=splice_reference(path,events.route,cp)
        cp.plan(path,g,False,tolerance,plant.meas_x0().copy(),[],t,DT,step==1,True,-1 if pose[3]<0 else 1)
        front=bool(path.is_segment_forward())
        final=path.path_id!=42 or path.ego_data.segment_start_idx>=collision.switch
        if step>1 and front!=previous:
            switched.append(t)
            if general and events.route is not None:
                events.reseed=True
        previous=front
        x=cp.trajX.T
        sat=collision.sat(x[1:])
        dx,dy,h=bench.goal_errors(pose,g)
        done=abs(dx)<.05 and abs(dy)<.05 and abs(h)<np.deg2rad(2.) and abs(pose[3])<.05
        hold=hold+1 if done else 0
        if general:
            events.update(cp,pose,x,sat,t,path.ego_data.segment_end_idx==len(path.x),done)
        _,acc,steer,_=cp.get_controls()
        a,delta=plant.u0
        u[:]=acc,np.clip(steer,u[1]-DT,u[1]+DT)
        slack=float(cp.solver.solver.get_flat('sl').max()) if general else 0.
        status[cp.status]+=1
        rows.append([t,*pose,float(a),float(delta),1000*float(cp.time_tot),int(cp.status),slack,float(sat.min()),final])
        if step%1000==0:
            print(case['id'],arm,t,round(dx,3),round(dy,3),dict(status),len(events.events) if general else 0,flush=True)
        if hold>=301:
            stop=t; break
    if general: events.pool.shutdown(wait=True)
    arr=np.asarray(rows,dtype=float)
    np.save(folder/'cycles.npy',arr)
    swept=collision.swept(arr[:,0],arr[:,1:4],arr[:,11]>0)
    any_collision=any(v['contact_samples_1ms']>0 for v in swept.values())
    limits=physical_metrics(*arr[:,4:7].T)
    rms=lambda v: float(np.sqrt(np.mean(v*v)))
    result=dict(case=case['id'],group=case['group'],arm=arm,success=stop is not None and not any_collision,
                collision=any_collision,timeout=stop is None,stop_s=stop,elapsed_s=float(arr[-1,0]),
                steering_rms_rad=rms(arr[:,6]),steering_rate_rms_rad_s=rms(np.diff(arr[:,6])/DT),
                solver_status_counts=dict(status),minimum_predicted_sat_m=float(arr[1:,10].min()),
                max_nominal_slack_m=float(arr[:,9].max()),swept=swept,limits=limits,
                events=events.events if general else [],injections=events.injections if general else [],
                phase_changes=switched,plane_refreshes=planes.refresh_count if general else 0,
                end_errors=bench.goal_errors(arr[-1,1:4],g),end_speed_mps=float(arr[-1,4]),
                duration_wall_s=(time.perf_counter_ns()-starts)*1e-9)
    bench.dump(folder/'metrics.json',result)
    print(case['id'],arm,result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('manifest',type=Path)
    cli.add_argument('case_id')
    cli.add_argument('arm',choices=['official','general'])
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    cases=json.loads(args.manifest.read_text())
    run(next(c for c in cases if c['id']==args.case_id),args.arm,args.output)
