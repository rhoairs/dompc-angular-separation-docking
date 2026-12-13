"""Online topology seeds followed by a single Dynamic Objective MPC on track 6."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "status4_solver_20261201"))
from soft_obstacle import SoftConstraints, PHYSICAL_MARGIN, array_values
from experiment import bench
from layout import Obstacles, audit, boundary_gap, official_boundaries
from online_halfplanes import aisle_schedule
from probe import cases
from schedule import supports
from search import HybridAStar
from witness import physical_metrics


WEIGHTS = ((1e5, 2e5), (1e5, 2e5))
BUFFER = .05
DT = .01
PRED_DT = .1


def closest(route, pose, forward):
    mask = route[:,3] == (1 if forward else -1)
    ids = np.flatnonzero(mask)
    if not ids.size:
        ids = np.arange(len(route))
    delta = route[ids,:3]-pose[:3]
    score = np.sum(delta[:,:2]**2,axis=1) + .5*(1-np.cos(delta[:,2]))
    return int(ids[np.argmin(score)])


def resample(route, x0, forward, horizon, theta_max):
    first = closest(route,x0,forward)
    options = np.flatnonzero(route[first:,3] != route[first,3])
    last = first+int(options[0])-1 if options.size else len(route)-1
    s = route[:,5]
    speed = np.zeros(horizon+1)
    arc = np.full(horizon+1,s[first])
    speed[0] = abs(x0[3])
    for k in range(horizon):
        arc[k+1] = min(s[last],arc[k]+PRED_DT*speed[k])
        target = min(1.0,np.sqrt(1.6*(s[last]-arc[k+1])))
        speed[k+1] = np.clip(target,speed[k]-.1,speed[k]+.1)
    pose = np.column_stack([np.interp(arc,s,route[:,j]) for j in (0,1,2,4)])
    xi = np.column_stack((pose[:,:3],speed*route[first,3],pose[:,3],np.minimum(x0[5]+arc-s[first],theta_max)))
    xi[0] = x0
    ui = np.clip(np.diff(xi[:,3:],axis=0)/PRED_DT,[-5.,-1.,0.],[5.,1.,10.])
    return xi,ui


def append_cusp_route(path, route, planner, forward_tail_trim):
    """Splice a temporary direction-labelled suffix without changing map walls."""
    k0 = max(path.ego_data.segment_start_idx+2,path.ego_data.ego_idx-5)
    step = planner.res
    end = max(route[np.flatnonzero(route[:,3]>0)[0],5]+1., route[-1,5]-forward_tail_trim)
    local_s = np.arange(int(np.ceil(end/step))+1)*step
    s = np.r_[path.s[:k0], path.s[k0]+local_s]
    xyh = np.column_stack([np.interp(local_s,route[:,5],route[:,k]) for k in range(3)])
    gear_indexes = np.minimum(np.searchsorted(route[:,5],local_s,side='right')-1,len(route)-1)
    direction = route[gear_indexes,3]>0
    steering = np.interp(local_s,route[:,5],route[:,4])
    # The splice occurs at driving speed. Retain that entry speed and taper the new reference.
    v_entry = abs(planner.x0_dead_time[3])
    speed_limits = np.maximum(1.1,v_entry + .12 - .65*local_s)
    wall_min,wall_max = path.border_min[k0],path.border_max[k0]
    result = bench.Reference(s,np.r_[path.x[:k0],xyh[:,0]],np.r_[path.y[:k0],xyh[:,1]],
                             np.r_[path.phi[:k0],xyh[:,2]],
                             np.r_[path.kappa[:k0],np.tan(steering)/planner.params.vehicle.wb*np.where(direction,1,-1)],
                             np.r_[path.directions[:k0],direction],np.r_[path.v_max[:k0],speed_limits],
                             np.r_[path.border_min[:k0],np.full(len(local_s),wall_min)],
                             np.r_[path.border_max[:k0],np.full(len(local_s),wall_max)],path_id=43)
    result.prepare_path(planner.params)
    result.prepare_bounds()
    result.ego_data.ego_idx = result.ego_data.max_ego_idx = k0
    result.set_relevant_idx()
    return result


class Topology:
    def __init__(self, box, wall, scenario, directory, early_distance, asynchronous):
        self.box = box
        self.center = box.mean(axis=0)
        self.obstacle = Obstacles([box])
        self.search = HybridAStar(box,wall,[bench.FRONT,bench.REAR,bench.HALF,bench.DIMS['wb'],bench.DIMS['delta_max']])
        self.injections = []
        self.events = []
        self.route = None
        self.scenario = scenario
        self.folder = directory
        self.slow_time = 0.
        self.last_attempt = -np.inf
        self.rescue = False
        self.early_attempts = 0
        self.use_pending_injection = False
        self.shifted = None
        self.last_gear = None
        self.early_distance = early_distance
        self.early_limit = 1 if early_distance is not None else 4
        self.tilted_nodes = 0
        self.unrotated_upstream_nodes = 0
        self.pool = ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.pending = None

    def stage_poses(self, planner, fallback):
        if self.route is None:
            return fallback
        xi, _ = resample(self.route,planner.x0_dead_time,planner.path.is_segment_forward(),planner.N,
                         planner.references.theta_f+planner.res)
        return xi

    def maybe_search(self, planner):
        if planner.path.is_segment_forward() and self.route is None:
            return
        q, t, goal = planner.x0_dead_time,planner.t_ros4vis,planner.goal_state
        physical = planner.x0_meas
        self.slow_time = self.slow_time+DT if abs(physical[3])<.05 else 0.
        if self.pending is not None:
            if self.pending.done():
                route,event = self.pending.result()
                self.pending = None
                self.accept(route,event,t)
            return
        dist = float(np.linalg.norm(q[:2]-self.center))
        visible = dist <= max(10., abs(q[3])*planner.Tf + .5)
        early_max = 10. if self.early_distance is None else self.early_distance
        early = self.route is None and self.early_attempts<self.early_limit and 6 <= dist <= early_max and visible and t-self.last_attempt>=.12
        ready_to_recover = self.scenario==1 or (planner.path.path_id==43 and planner.path.is_segment_forward())
        late = (not self.rescue and self.slow_time>=1.-1e-9 and np.linalg.norm(q[:2]-goal[:2])>.5
                and dist<10 and self.early_attempts>0 and t-self.last_attempt>=.25 and ready_to_recover)
        if not early and not late:
            return
        self.last_attempt = t
        self.early_attempts += int(early)
        self.rescue |= bool(late)
        gear = 1 if planner.path.is_segment_forward() else -1
        label = 'early' if early else 'stagnation'
        args = (q.copy(),goal.copy(),t,dist,float(physical[3]),label,gear)
        if self.pool is not None:
            self.pending = self.pool.submit(self.search_from,*args)
        else:
            route,event = self.search_from(*args)
            self.accept(route,event,t)

    def search_from(self, q, goal, t, dist, speed, label, gear):
        begin = perf_counter_ns()
        route, expanded = self.search.solve(q,goal,36.,self.scenario==2 and label=='early',allow_switch=False,gear=gear)
        if route is None and label=='stagnation':
            remaining = min(9.,44.-(perf_counter_ns()-begin)*1e-6)
            if remaining>1.:
                route, extra = self.search.solve(q,goal,remaining,False,allow_switch=self.scenario==1,gear=gear)
                expanded += extra
        path_clearance = None
        if route is not None:
            path_clearance = float(self.obstacle.gaps(route[:,:3]).min())
            if path_clearance<.02-1e-7:
                route = None
        ms = (perf_counter_ns()-begin)*1e-6
        if ms>50:
            route = None
        event = dict(t_s=t, trigger=label, obstacle_distance_m=dist, physical_obstacle_clearance_m=float(self.obstacle.distance(q[None,:3])[0]),
                     vehicle_speed_mps=speed, elapsed_ms=ms, expanded=expanded, path_found=route is not None,
                     delayed_state=q.tolist(),
                     minimum_route_sat_m=path_clearance)
        return route,event

    def accept(self, route, event, t):
        event['available_at_sim_s'] = t
        self.events.append(event)
        print('SEARCH',json.dumps(event),flush=True)
        if route is not None:
            self.route = route
            self.use_pending_injection = True
            np.save(self.folder/f'route_{round(t/DT):05d}.npy',route)

    def obstacle_planes(self, planner, guide):
        planes,_ = supports(self.box,guide[:,:3])
        self.tilted_nodes = 0
        self.unrotated_upstream_nodes = 0
        if self.route is None:
            return planes
        car = bench.corners(guide[:,:3])
        offsets = guide[:,:2]-self.center
        distance = np.linalg.norm(offsets,axis=1)
        lateral = np.column_stack((-np.sin(guide[:,2]),np.cos(guide[:,2])))
        longitudinal = np.column_stack((np.cos(guide[:,2]),np.sin(guide[:,2])))
        route_point = self.route[np.argmin(np.linalg.norm(self.route[:,:2]-self.center,axis=1)),:2]
        forward = planner.path.is_segment_forward()
        travel = longitudinal if forward else -longitudinal
        upstream = np.einsum('ni,ni->n',-offsets,travel)>1.5
        if self.shifted is not None and self.last_gear == forward:
            new,gap = supports(self.box,self.shifted[:,:3])
            agree = np.sum(new[:,:2]*planes[:,:2],axis=1)>.98
            use = agree & (gap>=.11)
            planes[use] = new[use]
        choose = upstream & (distance<10.) & (np.abs(np.sum(planes[:,:2]*lateral,axis=1))<.5)
        if np.any(choose):
            side = np.sign(lateral[choose]@(route_point-self.center))
            side[side==0.] = 1.
            tilt = np.sqrt(.75)*travel[choose] - .5*side[:,None]*lateral[choose]
            b = np.min(tilt@self.box.T,axis=1)
            # The rotated plane must still separate the topology seed's rectangle.
            good = (b-np.einsum('ni,nci->nc',tilt,car[choose]).max(axis=1))>=.02
            slots = np.flatnonzero(choose)[good]
            planes[slots] = np.c_[tilt[good],b[good]-bench.BUFFER]
            self.tilted_nodes = int(good.sum())
            self.unrotated_upstream_nodes = int((~good).sum())
        return planes


def run(scenario, name, timeout, early_distance, shift, asynchronous, forward_tail_trim, capture_90,
        forward_axis_plane):
    folder = HERE/'results'/name
    folder.mkdir(parents=True, exist_ok=True)
    goal,*boxes = cases()
    box = boxes[scenario-1]
    goal_axis = np.array([np.cos(goal[2]),np.sin(goal[2])])
    forward_margin = PHYSICAL_MARGIN+.04
    goal_plane_bound = float(np.min(box@goal_axis)-forward_margin)
    if forward_axis_plane:
        assert scenario == 2 and np.max(bench.corners(goal)@goal_axis) < goal_plane_bound
    wall = official_boundaries()
    topology = Topology(box,wall,scenario,folder,early_distance,asynchronous)
    # Compile and warm the search kernel before the simulation clock starts.
    topology.search.solve(np.r_[goal,0.,0.,0.],goal,.2)
    topology.search.solve(np.r_[goal,0.,0.,0.],goal,.2,allow_switch=True)
    margin = PHYSICAL_MARGIN+BUFFER
    if capture_90:
        from diagnose import SnapshotCosts
        cart_soft = SnapshotCosts('cartesian',WEIGHTS,BUFFER)
    else:
        cart_soft = SoftConstraints('cartesian',WEIGHTS,BUFFER)
    bench.native.EXP = folder
    bench.native.original_model = bench.augment(bench.native.original_model,9,False)
    bench.native.original_solver = cart_soft.factory(bench.native.original_solver)
    select_aisle = aisle_schedule(None)

    class DockingPlanner(bench.native.Planner):
        def __init__(self):
            super().__init__('external','simulation')
            self.pending_path = None
            self.custom_path = None

        def prep_mpc(self, t):
            super().prep_mpc(t)
            topology.maybe_search(self)
            if topology.use_pending_injection and scenario==2 and self.custom_path is None and self.pending_path is None:
                self.pending_path = append_cusp_route(self.path,topology.route,self,forward_tail_trim)
            fallback = self.solver.solver.get_flat('x').reshape(self.N+1,-1)
            fallback[0] = self.x0_dead_time
            guide = topology.stage_poses(self,fallback)
            apply = topology.use_pending_injection and (scenario==1 or self.custom_path is not None)
            if apply:
                xi, ui = resample(topology.route,self.x0_dead_time,self.path.is_segment_forward(),self.N,self.references.theta_f+self.res)
                self.solver.solver.set_flat('x',xi.ravel())
                self.solver.solver.set_flat('u',ui.ravel())
                topology.injections.append(dict(t_s=t,speed_mps=float(self.x0_meas[3]),vehicle_xy=self.x0_meas[:2].tolist(),
                                                obstacle_distance_m=float(np.linalg.norm(self.x0_meas[:2]-topology.center))))
                topology.use_pending_injection = False
            obstacles = topology.obstacle_planes(self,guide)
            aisle = select_aisle(guide,self)
            cart = np.concatenate((obstacles[:,None,:],aisle),axis=1)
            cart[:,:,2]-=np.linalg.norm(cart[:,:,:2],axis=-1)*np.r_[margin-.10,np.full(8,margin-.085)]
            if forward_axis_plane and self.custom_path is self.path and self.path.is_segment_forward():
                # The forward approach ends on this side of the obstacle. Keep its physical
                # support plane active without reusing the reverse detour's oblique plane.
                cart[:,0,:2] = goal_axis
                cart[:,0,2] = goal_plane_bound
            self.current_planes = cart
            pw = self.param_setter.all_param
            pw[self.param_setter.obstacle_support_plane_idxs,:] = cart.reshape(self.N+1,-1).T
            self.solver.solver.set_flat('p',np.ascontiguousarray(pw.T).ravel())

    cp = DockingPlanner()
    path, goal, initial = bench.make_reference(cp.params)
    plant,_ = bench.native.make_vehicle(initial,prefix=False)
    controls = np.zeros(2)
    rows = []
    cadence = Counter()
    settle = None
    hold = 0
    switch_events = []
    start = perf_counter_ns()
    rows.append(dict(t=0.,x=initial[0],y=initial[1],phi=initial[2],v=0.,a=0.,delta=0.,status=None,
                     plan_ms=None,solve_ms=None,pred_sat=None,slack=None,forward=True,theta=0.,
                     next_a=0.,next_delta=0.,reference_id=path.path_id,tilted_nodes=0,unrotated_upstream_nodes=0))
    previous_forward = True
    with (folder/'cycles.jsonl').open('w',buffering=1) as cycles:
        for i in range(1,round(timeout/DT)+1):
            t=i*DT
            plant.integrate(*controls,t,False,False)
            pose=plant.x0.copy()
            a,delta=plant.u0
            if cp.pending_path is not None:
                path=cp.custom_path=cp.pending_path
                cp.pending_path=None
            cp.plan(path,goal,False,bench.GoalTolerance(.05,.05,2.),plant.meas_x0().copy(),[],t,DT,i==1,True,-1 if pose[3]<0 else 1)
            forward=bool(path.is_segment_forward())
            if forward!=previous_forward:
                switch_events.append(dict(time_s=t,forward=forward,position=pose[:2].tolist(),speed_mps=float(pose[3])))
                if cp.custom_path is not None:
                    topology.use_pending_injection=True
                previous_forward=forward
            _,next_a,next_delta,_=cp.get_controls()
            controls[:]=next_a,np.clip(next_delta,controls[1]-DT,controls[1]+DT)
            if capture_90 and i==9000:
                cart_soft.dump_frame(folder,cp,pose,goal,topology.obstacle,controls)
            x=cp.solver.solver.get_flat('x').reshape(cp.N+1,-1)
            topology.shifted=x.copy() if cp.status==0 else None
            if shift and topology.shifted is not None:
                step = DT/PRED_DT
                topology.shifted[:-1] = (1-step)*x[:-1] + step*x[1:]
            topology.last_gear=forward
            sl=cp.solver.solver.get_flat('sl')
            su=cp.solver.solver.get_flat('su')
            sats=topology.obstacle.gaps(x[1:,:3]).ravel()
            status=int(cp.status)
            cadence[status]+=1
            row=dict(t=t,x=float(pose[0]),y=float(pose[1]),phi=float(pose[2]),v=float(pose[3]),a=float(a),delta=float(delta),
                     status=status,plan_ms=1000*cp.t_plan,solve_ms=1000*float(cp.time_tot),pred_sat=float(sats.min()),
                     slack=float(max(sl.max(),su.max())),forward=forward,theta=float(cp.x0[5]),next_a=float(controls[0]),
                     next_delta=float(controls[1]),reference_id=path.path_id,tilted_nodes=topology.tilted_nodes,
                     unrotated_upstream_nodes=topology.unrotated_upstream_nodes)
            cycles.write(json.dumps(row,allow_nan=False)+'\n')
            rows.append(row)
            e=bench.goal_errors(pose,goal)
            hold=hold+1 if abs(e[0])<.05 and abs(e[1])<.05 and abs(e[2])<np.deg2rad(2.) and abs(pose[3])<.05 else 0
            if i%500==0:
                print(name,t,pose.tolist(),e,max(hold,0),flush=True)
            if hold>=301:
                settle=t
                break
    if topology.pool is not None:
        topology.pool.shutdown(wait=True)
    with (folder/'trajectory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pose=np.array([[r['x'],r['y'],r['phi']] for r in rows])
    times=np.array([r['t'] for r in rows])
    # All docking maneuvers touch the final map segment, including case 2's forward suffix.
    reverse_section = np.array([not r['forward'] or r['reference_id']==43 for r in rows])
    spatial=audit(times,pose,reverse_section,box)
    limits=physical_metrics(*np.array([[r[k] for k in ('v','a','delta')] for r in rows]).T)
    solve_ms=np.array([r['solve_ms'] for r in rows[1:]])
    search_ms=[e['elapsed_ms'] for e in topology.events]
    clearance={k:v['continuous_interp_lower_bound_m'] for k,v in spatial.items()}
    result=dict(scene=scenario,track_switch=6,offline_warm_start_disabled=True,controller_instances=1,
                early_trigger_distance_m=early_distance,prediction_shift=shift,async_search=asynchronous,
                forward_virtual_reference_trim_m=forward_tail_trim,
                final_forward_obstacle_margin_m=forward_margin if forward_axis_plane else None,
                final_forward_obstacle_plane=bool(forward_axis_plane),
                online_search=topology.events,injections=topology.injections,switch_events=switch_events,
                online_search_median_ms=float(np.median(search_ms)) if search_ms else None,
                online_search_max_ms=max(search_ms,default=None),settled_time_s=settle,elapsed_s=float(times[-1]),
                solve_count=sum(cadence.values()),solver_status_counts=dict(cadence),status_zero_fraction=cadence[0]/sum(cadence.values()),
                solve_median_ms=float(np.median(solve_ms)),solve_p95_ms=float(np.quantile(solve_ms,.95)),
                minimum_predicted_sat_m=min(r['pred_sat'] for r in rows[1:]),max_nominal_slack_m=max(r['slack'] for r in rows[1:]),
                minimum_actual_clearance_m=clearance,actual_swept=spatial,limits=limits,final_errors=bench.goal_errors(pose[-1],goal),
                wall_s=(perf_counter_ns()-start)*1e-9,
                qualified=settle is not None and limits['physical_limit_count']==0 and cadence[4]==0 and min(clearance.values())>=.06)
    bench.dump(folder/'metrics.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scenario',type=int,choices=[1,2])
    parser.add_argument('name')
    parser.add_argument('--timeout',type=float,default=100.)
    parser.add_argument('--early-distance',type=float)
    parser.add_argument('--shift-prediction',action='store_true')
    parser.add_argument('--async-search',action='store_true')
    parser.add_argument('--forward-tail-trim',type=float,default=0.)
    parser.add_argument('--capture-90',action='store_true')
    parser.add_argument('--forward-axis-plane',action='store_true')
    args=parser.parse_args()
    if args.early_distance is not None and not 6 < args.early_distance <= 10:
        parser.error('--early-distance must be in (6, 10] m')
    if args.forward_axis_plane and args.scenario != 2:
        parser.error('--forward-axis-plane requires scenario two')
    run(args.scenario,args.name,args.timeout,args.early_distance,args.shift_prediction,args.async_search,
        args.forward_tail_trim,args.capture_90,args.forward_axis_plane)
