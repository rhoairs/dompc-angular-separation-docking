"""Frozen-map closed loop of the native Dynamic Objective MPC with compact OBCA."""
import argparse
from collections import Counter, deque
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

from compact_model import (
    ALPHA_STEP, ALPHA_WEIGHT, ETA_WEIGHT, WALL_L1, WALL_L2,
    Separators, model_factory, solver_factory,
)
from local_search import HybridAStar, advance
from local_walls import LocalWalls, MARGIN as WALL_MARGIN, SLOTS as WALL_SLOTS
from obca_geometry import Collision, GEOMETRY, HERE, bench, map_data

sys.path.insert(0,str(HERE.parent/'topology_warm_start_20261201'))
from closed_loop import resample
from witness import physical_metrics

DT=.01
TIMEOUT=100.
DELAY_TICKS=3
WINDOW=8.
LOCK_DISTANCE=2.5
SEARCH_CLEARANCE=.02  # unchanged from the 9/20 search branch
WARNING=.15
ALIGNMENT_LENGTH=1.8
SWITCH_POSITION_TOL=.18
SWITCH_HEADING_TOL=np.deg2rad(6.)
OFFICIAL_SOLVER=bench.native.original_solver
OFFICIAL_MODEL=bench.native.original_model


class OriginalAisle:
    """Retain every original Frenet map sample and append only exterior reference data."""
    def __init__(self, track):
        self.track=track
        self.end=np.array([track['x'][-1],track['y'][-1]])
        tangent=self.end-np.array([track['x'][-2],track['y'][-2]])
        self.tangent=tangent/np.linalg.norm(tangent)

    def exterior_index(self, route, gear):
        outside=(route[:,:2]-self.end)@self.tangent>=0.
        indices=np.flatnonzero(outside)
        if not len(indices):
            return None
        first=int(indices[0])
        if first and np.any(route[:first,3]!=gear):
            return None
        return first

    def append(self, path, route, first, planner):
        track=self.track
        suffix=route[first:]
        if len(suffix)<2:
            raise ValueError('The exterior reference needs at least two points')
        connector=np.linalg.norm(suffix[0,:2]-self.end)
        distance=connector+suffix[:,5]-suffix[0,5]
        step=planner.res
        arc=np.arange(1,int(np.ceil(distance[-1]/step))+1)*step
        suffix_yaw=np.unwrap(np.r_[track['phi'][-1],suffix[:,2]])
        arc_grid=np.r_[0.,distance]
        tail_x=np.interp(arc,arc_grid,np.r_[self.end[0],suffix[:,0]])
        tail_y=np.interp(arc,arc_grid,np.r_[self.end[1],suffix[:,1]])
        tail_phi=np.interp(arc,arc_grid,suffix_yaw)
        tail_steer=np.interp(arc,distance,suffix[:,4])
        tail_indices=np.clip(np.searchsorted(distance,arc,side='right')-1,0,len(suffix)-1)
        gear=suffix[tail_indices,3]
        speed=np.maximum(1.1,abs(planner.x0_dead_time[3])+.12-.65*arc)
        result=bench.Reference(np.r_[track['s'],track['s'][-1]+arc],
                               np.r_[track['x'],tail_x],np.r_[track['y'],tail_y],
                               np.r_[track['phi'],tail_phi],
                               np.r_[track['kappa'],np.tan(tail_steer)*gear/GEOMETRY[3]],
                               np.r_[track['directions'],gear>0],np.r_[np.full_like(track['s'],10.),speed],
                               np.r_[track['lo'],np.full(len(arc),track['lo'][-1])],
                               np.r_[track['hi'],np.full(len(arc),track['hi'][-1])],path_id=path.path_id+1)
        result.prepare_path(planner.params)
        result.prepare_bounds()
        result.ego_data.ego_idx=result.ego_data.max_ego_idx=min(path.ego_data.ego_idx,len(track['s'])-1)
        result.set_relevant_idx()
        return result


class Recovery:
    """Wall clocks only record timing. Search acceptance follows simulation ticks."""
    def __init__(self, collision, goal, aisle):
        self.collision=collision
        self.goal=goal
        self.aisle=aisle
        self.original_end=aisle.track['s'][-1]
        self.search=HybridAStar(collision.boxes,collision.walls[:,collision.switch:],GEOMETRY)
        self.window_open=False
        self.pending=None
        self.route=None
        self.route_changes=None
        self.locked_at=None
        self.last_request=-1000
        self.requests=Counter()
        self.accepts=Counter()
        self.events=[]
        self.injections=[]
        self.positions=deque(maxlen=101)
        self.slow_ticks=0

    def warm_kernel(self):
        self.search.solve(np.r_[self.goal,0.],self.goal,1,margin=0.)

    def advance_tick(self, tick, pose, done):
        delta=self.goal[:2]-pose[:2]
        distance=np.linalg.norm(delta)
        toward_goal=pose[3]*np.dot(delta,[np.cos(pose[2]),np.sin(pose[2])])
        if self.locked_at is None and distance<=LOCK_DISTANCE and toward_goal>1e-3*distance:
            self.locked_at=tick
        if self.pending is None or tick<self.pending[0]:
            return False
        due,route,event=self.pending
        self.pending=None
        event['available_tick']=tick
        event['available_s']=tick*DT
        if route is None:
            return False
        if self.locked_at is not None or done:
            event['discarded']='approach_locked_or_goal_reached'
            return False
        if tick!=due:
            raise AssertionError('The deterministic injection tick was missed')
        self.accepts[event['slot']]+=1
        self.route=route
        self.route_changes=event['route_gear_changes']
        event['accepted']=True
        event['injection_tick']=tick
        self.injections.append(dict(tick=tick,tick_s=tick*DT,slot=event['slot'],
                                    gear_changes=event['route_gear_changes'],
                                    reference_changed=bool(event['route_gear_changes'])))
        self.positions.clear()
        self.slow_ticks=0
        return True

    def find(self, state, gear, recovery):
        t=time.perf_counter_ns()
        entry=np.asarray([advance(*self.goal,0.,-gear*d) for d in np.linspace(0.,GEOMETRY[1],9)])
        flips=bool(self.collision.sat(entry).min()<SEARCH_CLEARANCE)
        straight=dict(terminal_gear=-gear,aligned=True,aligned_length=ALIGNMENT_LENGTH)
        if recovery or flips:
            attempts=[dict(max_expansions=3000,**straight),
                      dict(max_expansions=4000,allow_switch=True,**straight)]
        else:
            attempts=[dict(max_expansions=4000),
                      dict(max_expansions=3000,allow_switch=True,**straight)]
        details=[]
        route=None
        changes=0
        for settings in attempts:
            route,expanded,grid_ms,reason=self.search.solve(state,self.goal,gear=gear,
                                                             margin=SEARCH_CLEARANCE,**settings)
            if route is not None:
                changes=int(route[0,3]!=gear)+int(np.count_nonzero(np.diff(route[:,3])))
                if (changes>1 or (recovery and changes!=1)
                        or self.collision.sat(route[:,:3]).min()<SEARCH_CLEARANCE-1e-9):
                    route=None
                    reason='returned_route_rejected'
                elif changes:
                    first=self.aisle.exterior_index(route,gear)
                    if first is None or first>=len(route)-1:
                        route=None
                        reason='switch_before_original_exit'
            details.append(dict(expanded=expanded,dijkstra_ms=grid_ms,exit=reason,**settings))
            if route is not None:
                break
        duration=(time.perf_counter_ns()-t)*1e-6
        return route,dict(found=route is not None,search_ms=duration,
                          route_gear_changes=changes if route is not None else None,attempts=details)

    def update(self, cp, pose, prediction, sat, tick, final, done):
        self.positions.append(pose[:2].copy())
        self.slow_ticks=self.slow_ticks+1 if abs(pose[3])<.05 and not done else 0
        real_stall=(self.slow_ticks>=100 and len(self.positions)==101
                    and np.linalg.norm(self.positions[-1]-self.positions[0])<=.025)
        if cp.path.path_id==42 and final:
            self.window_open|=bool(cp.x0_dead_time[5]>=self.original_end-WINDOW)
        if (done or self.locked_at is not None or self.pending is not None or tick-self.last_request<150
                or not (self.window_open or real_stall)):
            return
        if not final and self.route is None:
            # A planned native cusp and its brief stop remain part of the original maneuver.
            return
        dx,dy,yaw=bench.goal_errors(prediction[-1],self.goal)
        forecast=(np.hypot(dx,dy)>.30 or abs(yaw)>np.deg2rad(5.)) and np.max(abs(prediction[-10:,3]))<.05
        if not self.accepts['avoidance'] and self.requests['avoidance']<3 and (
                (self.window_open and (sat.min()<WARNING or (final and forecast))) or real_stall):
            slot='avoidance'
        elif real_stall and not self.accepts['recovery'] and self.requests['recovery']<3:
            slot='recovery'
        else:
            return
        reasons=[]
        if sat.min()<WARNING:
            reasons.append('predicted_clearance')
        if final and forecast:
            reasons.append('predicted_stagnation')
        if real_stall:
            reasons.append('actual_stagnation')
        state=cp.x0_dead_time.copy()
        gear=1 if cp.path.is_segment_forward() else -1
        route,info=self.find(state,gear,slot=='recovery')
        self.requests[slot]+=1
        self.last_request=tick
        event=dict(trigger_tick=tick,trigger_s=tick*DT,due_tick=tick+DELAY_TICKS,slot=slot,
                   reasons=reasons,delayed_state=state.tolist(),min_predicted_sat_m=float(sat.min()),
                   distance_to_goal_m=float(np.linalg.norm(pose[:2]-self.goal[:2])),**info)
        self.events.append(event)
        self.pending=(tick+DELAY_TICKS,route,event)


def run(case, output, max_ticks=None):
    folder=output/case['id']/'obca'
    folder.mkdir(parents=True,exist_ok=True)
    track=map_data(case)
    goal=np.asarray(case['goal'])
    collision=Collision(case['obstacles'],track)
    aisle=OriginalAisle(track)
    recovery=Recovery(collision,goal,aisle)
    recovery.warm_kernel()
    walls=LocalWalls(collision,track)
    walls.select(np.stack((goal,goal)))
    bench.native.EXP=HERE/'build'/'obca_angle_trust_qp1'
    bench.native.original_solver=solver_factory(OFFICIAL_SOLVER)
    bench.native.original_model=model_factory(OFFICIAL_MODEL)

    class Planner(bench.native.Planner):
        def __init__(self):
            super().__init__('external','simulation')
            self.separators=Separators(collision.boxes,goal,self.N,GEOMETRY[3])
            self.inject=False
            self.separator_indices=self.param_setter.obca_slots_idxs
            self.wall_indices=self.param_setter.local_walls_idxs
            self.neutral_walls=np.tile([0.,0.,1.],(self.N+1,WALL_SLOTS))
            self.guide_indices=[getattr(self.param_setter,key+'_idxs')[1:]
                                for key in ('q_frenet','q_frenet_e','q_frenet_outside')]
            self.aux=None
            self.switch_guard=None
            self.active_walls=0
            self.packed_params=None
            self.solver_stats_stdout=io.StringIO()

        @property
        def raw(self):
            return self.solver.solver.raw

        def project_on_path(self):
            end=self.path.ego_data.segment_end_idx
            super().project_on_path()
            generated_cusp=len(track['s'])<=end<len(self.path.s)
            if self.path.path_id==42 or not generated_cusp or self.path.ego_data.ego_idx<end:
                return
            cusp=np.array([self.path.x[end],self.path.y[end],self.path.phi[end]])
            dx,dy,heading=bench.goal_errors(self.x0,cusp)
            good=np.hypot(dx,dy)<=SWITCH_POSITION_TOL and abs(heading)<=SWITCH_HEADING_TOL and abs(self.x0[3])<.1
            self.switch_guard=dict(position_m=float(np.hypot(dx,dy)),heading_deg=float(np.rad2deg(heading)),
                                   speed_mps=float(self.x0[3]),accepted=bool(good))
            if not good:
                self.path.ego_data.ego_idx=end-1
                self.path.ego_data.max_ego_idx=min(self.path.ego_data.max_ego_idx,end-1)

        def prep_mpc(self,t):
            super().prep_mpc(t)
            states=self.raw.get_flat('x').reshape(self.N+1,-1)
            physical=self.raw.get_flat('u').reshape(self.N,-1)[:,:3]
            states[0]=self.x0_dead_time
            if self.inject:
                states,physical=resample(recovery.route,self.x0_dead_time,self.path.is_segment_forward(),
                                         self.N,self.references.theta_f+self.res)
                self.raw.set_flat('x',states.ravel())
            final_segment=self.path.ego_data.segment_end_idx==len(self.path.x)
            aux,packed=self.separators.prepare(states,final_segment,self.inject,round(t/DT))
            self.packed_params=packed
            self.angle_reference=aux[:,:,0].copy()
            self.raw.set_flat('u',np.column_stack((physical,aux.reshape(self.N,-1))).ravel())
            self.separators.refresh_bounds(self.raw,aux)
            params=np.ascontiguousarray(self.param_setter.all_param.T)
            params[:,self.separator_indices]=packed
            exit_phase=self.path.path_id!=42 or self.path.ego_data.segment_start_idx>=collision.switch
            wall=walls.select(states) if exit_phase else self.neutral_walls
            params[:,self.wall_indices]=wall
            self.active_walls=np.count_nonzero((wall[:,0::3]!=0)|(wall[:,1::3]!=0))
            if self.path.path_id!=42:
                end=self.path.ego_data.segment_end_idx
                before_cusp=len(track['s'])<=end<len(self.path.s) and not final_segment
                if before_cusp:
                    # Keep the yaw/contour objective at the local switch,
                    # including when the stock blend selects outside weights.
                    approach=self.path.s[end]-self.x0_dead_time[5]
                    mix=np.clip((2.*GEOMETRY[3]-approach)/GEOMETRY[3],0.,1.)
                elif final_segment and self.path.is_segment_forward():
                    _,lat,yaw=bench.goal_errors(self.x0_dead_time,goal)
                    misalignment=max(abs(lat)/.10,abs(yaw)/SWITCH_HEADING_TOL)
                    mix=np.clip((misalignment-.3)/.7,0.,1.)
                else:
                    mix=0.
                if mix>0.:
                    for indices in self.guide_indices:
                        native=params[:,indices]
                        params[:,indices]=native+mix*np.maximum(np.array([160.,45.])-native,0.)
                    if before_cusp:
                        outside=self.guide_indices[-1]
                        params[-1,outside[1]]=max(params[-1,outside[1]],mix*self.params.solver.q_frenet_N[2])
            self.raw.set_flat('p',params.ravel())

        def extract_traj(self,t):
            x=self.raw.get_flat('x').reshape(self.N+1,-1)
            u=self.raw.get_flat('u').reshape(self.N,-1)
            self.trajX[:]=x.T
            self.trajU[:]=u[:,:3].T
            self.aux=self.separators.store(u,x[-1])
            self.t_traj_calc=t
            self.u0=self.trajU[:,0]
            self.first_traj_planned=True

        def project_goal_pose_on_path(self):
            if self.path.path_id!=42:
                return self.path.goal_index
            return super().project_goal_pose_on_path()

    planner=Planner()
    path=bench.Reference(track['s'],track['x'].copy(),track['y'].copy(),track['phi'].copy(),track['kappa'],
                         track['directions'],np.full_like(track['s'],10.),track['lo'],track['hi'])
    path.prepare_path(planner.params)
    path.prepare_bounds()
    path.set_relevant_idx()
    initial=np.array([track['x'][0],track['y'][0],track['phi'][0],0.,0.])
    plant,_=bench.native.make_vehicle(initial,prefix=False)
    commands=np.zeros(2)
    tolerance=bench.GoalTolerance(.05,.05,2.)
    phase_changes=[]
    switch_diagnostics=[]
    previous_gear=False
    previous_done=False
    counter=Counter()
    rows=[[0.,*initial[:4],0.,0.,0.,0,0.,1.,False,0.,0.,0.,0.,0.,0.,0.]]
    separator_history=[]
    hold=0
    stop=None
    started=time.perf_counter_ns()
    for tick in range(1,(max_ticks or round(TIMEOUT/DT))+1):
        t=tick*DT
        plant.integrate(*commands,t,False,False)
        pose=plant.x0.copy()
        planner.inject=recovery.advance_tick(tick,pose,previous_done)
        if planner.inject and recovery.route_changes:
            gear=1 if path.is_segment_forward() else -1
            first=aisle.exterior_index(recovery.route,gear)
            assert first is not None
            path=aisle.append(path,recovery.route,first,planner)
        planner.plan(path,goal,False,tolerance,plant.meas_x0().copy(),[],t,DT,tick==1,True,-1 if pose[3]<0 else 1)
        gear=bool(path.is_segment_forward())
        post_native_switch=path.path_id!=42 or path.ego_data.segment_start_idx>=collision.switch
        if tick>1 and gear!=previous_gear:
            phase_changes.append(t)
            if planner.switch_guard is not None:
                switch_diagnostics.append(dict(time_s=t,**planner.switch_guard))
        previous_gear=gear
        prediction=planner.trajX.T
        distances=collision.sat(prediction[1:])
        dx,dy,yaw=bench.goal_errors(pose,goal)
        done=abs(dx)<.05 and abs(dy)<.05 and abs(yaw)<np.deg2rad(2.) and abs(pose[3])<.05
        previous_done=done
        hold=hold+1 if done else 0
        recovery.update(planner,pose,prediction,distances,tick,path.ego_data.segment_end_idx==len(path.x),done)
        _,acc,steer,_=planner.get_controls()
        a,delta=plant.u0
        commands[:]=acc,np.clip(steer,commands[1]-DT,commands[1]+DT)
        slacks=planner.raw.get_flat('sl').reshape(planner.N,-1)
        slack=float(slacks.max())
        hard=planner.separators.hard_residual(planner.aux)
        angle_delta=float(np.max(abs(planner.aux[:,:,0]-planner.angle_reference)))
        nonlinear=planner.separators.nonlinear_residual(prediction,planner.aux,slacks)
        # acados 0.4.4 prints the statistics dimensions on each read.
        with redirect_stdout(planner.solver_stats_stdout):
            qp_iter=int(np.asarray(planner.raw.get_stats('qp_iter')).ravel()[-1])
        planner.solver_stats_stdout.seek(0)
        planner.solver_stats_stdout.truncate()
        counter[planner.status]+=1
        k_min=1+int(np.argmin(distances.min(axis=1)))
        rows.append([t,*pose,float(a),float(delta),1000*float(planner.time_tot),int(planner.status),slack,
                     float(distances.min()),post_native_switch,hard,planner.packed_params[-1,0],
                     k_min,planner.active_walls,angle_delta,nonlinear,qp_iter])
        separator_history.append(planner.aux.astype(np.float32))
        if tick%1000==0:
            print(case['id'],t,round(dx,3),round(dy,3),dict(counter),len(recovery.events),flush=True)
        if hold>=301:
            stop=t
            break
    cycles=np.asarray(rows)
    np.save(folder/'cycles.npy',cycles)
    np.save(folder/'optimized_separators.npy',np.asarray(separator_history))
    swept=collision.swept(cycles[:,0],cycles[:,1:4],cycles[:,11]>0)
    collided=any(v['contact_samples_1ms']>0 for v in swept.values())
    rms=lambda v: float(np.sqrt(np.mean(v*v)))
    injection_tick=recovery.injections[0]['tick'] if recovery.injections else None
    post_sat=float(cycles[injection_tick:,10].min()) if injection_tick is not None else None
    worst=cycles[1+int(np.argmin(cycles[1:,10]))]
    post_residual=float(cycles[injection_tick:,17].max()) if injection_tick is not None else None
    active=cycles[1:,15]>0
    in_window=(cycles[1:,0]>=42.-1e-9)&(cycles[1:,0]<=50.+1e-9)
    def qp_window(mask):
        section=cycles[1:][mask]
        if not len(section):
            return None
        return dict(frames=len(section),mean_qp_iter=float(section[:,18].mean()),
                    max_qp_iter=int(section[:,18].max()),
                    p95_ms=float(np.quantile(section[:,7],.95)))
    result=dict(case=case['id'],group=case['group'],arm='obca',success=stop is not None and not collided,
                collision=collided,timeout=stop is None,stop_s=stop,elapsed_s=float(cycles[-1,0]),
                steering_rms_rad=rms(cycles[:,6]),steering_rate_rms_rad_s=rms(np.diff(cycles[:,6])/DT),
                solver_status_counts=dict(counter),minimum_predicted_sat_m=float(worst[10]),
                minimum_predicted_sat_tick=round(worst[0]/DT),minimum_predicted_sat_node=int(worst[14]),
                minimum_predicted_sat_after_injection_m=post_sat,local_wall_margin_m=WALL_MARGIN,
                max_active_wall_planes=int(cycles[:,15].max()),switch_diagnostics=switch_diagnostics,
                angle_trust_step_rad=ALPHA_STEP,alpha_regularization=ALPHA_WEIGHT,eta_regularization=ETA_WEIGHT,
                wall_l1=WALL_L1,wall_l2=WALL_L2,max_angle_step_rad=float(cycles[:,16].max()),
                angle_bound_excess_frames=int(np.count_nonzero(cycles[:,16]>ALPHA_STEP+1e-6)),
                max_nonlinear_body_residual_m=float(cycles[:,17].max()),
                max_nonlinear_body_residual_after_injection_m=post_residual,
                qp_wall_active=qp_window(active),qp_wall_active_42_50=qp_window(active&in_window),
                qp_wall_inactive=qp_window(~active),
                latest_local_switch_guard=planner.switch_guard,
                max_nominal_slack_m=float(cycles[:,9].max()),max_hard_obstacle_residual_m=float(cycles[:,12].max()),
                swept=swept,limits=physical_metrics(*cycles[:,4:7].T),
                goal_sat_m=planner.separators.goal_gaps.tolist(),margins_m=planner.separators.margins.tolist(),
                events=recovery.events,injections=recovery.injections,phase_changes=phase_changes,
                terminal_activation_events=planner.separators.mode_history,approach_locked_tick=recovery.locked_at,
                elapsed_wall_s=(time.perf_counter_ns()-started)*1e-9,end_errors=bench.goal_errors(cycles[-1,1:4],goal),
                end_speed_mps=float(cycles[-1,4]),offline_seed=False)
    bench.dump(folder/'metrics.json',result)
    print(case['id'],'settled',stop,'collision',collided,'status',dict(counter),'events',
          len(recovery.events),'accepted',len(recovery.injections),flush=True)
    return result


def cases():
    return {case['id']:case for name in ('regression','benchmark')
            for case in json.loads((HERE/f'{name}.json').read_text())}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case')
    parser.add_argument('output',type=Path)
    parser.add_argument('--ticks',type=int)
    args=parser.parse_args()
    run(cases()[args.case],args.output,args.ticks)
