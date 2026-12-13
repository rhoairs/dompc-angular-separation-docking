"""Run paired single-process ablations without editing the frozen controller."""
import argparse
from collections import Counter
from contextlib import redirect_stderr,redirect_stdout
import csv
import hashlib
import os
from pathlib import Path
import sys
import types

import numpy as np

from common import FROZEN, HERE, RESULTS, assert_frozen, read

sys.path.insert(0,str(FROZEN))
from obca_geometry import bench
import dual_obca

ARMS=('angle','dual')


def hook(source,old,new):
    if source.count(old)!=1:
        raise RuntimeError(f'Frozen source anchor changed: {old}')
    return source.replace(old,new)


def make_runner(arm):
    source=(FROZEN/'run_obca.py').read_text()
    source=hook(source,"    bench.native.EXP=HERE/'build'/'obca_angle_trust_qp1'",
                f"    bench.native.EXP=SUPPLEMENT/'build'/'{arm}'")
    if arm=='dual':
        source=hook(source,"    folder=output/case['id']/'obca'","    folder=output/case['id']/'dual'")
        source=hook(source,"group=case['group'],arm='obca'", "group=case['group'],arm='dual'")
        source=hook(source,'            self.separator_indices=self.param_setter.obca_slots_idxs',
                    '            self.separator_indices=self.param_setter.obca_slots_idxs\n'
                    '            self.dual_indices=self.param_setter.dual_geometry_idxs')
        source=hook(source,'            aux,packed=self.separators.prepare(states,final_segment,self.inject,round(t/DT))',
                    '            aux,packed,dual_p=self.separators.prepare(states,final_segment,self.inject,round(t/DT))')
        source=hook(source,'            self.angle_reference=aux[:,:,0].copy()\n','')
        source=hook(source,'            self.separators.refresh_bounds(self.raw,aux)\n','')
        source=hook(source,'            params[:,self.separator_indices]=packed',
                    '            params[:,self.separator_indices]=packed\n            params[:,self.dual_indices]=dual_p')
        source=hook(source,'''        slacks=planner.raw.get_flat('sl').reshape(planner.N,-1)
        slack=float(slacks.max())
        hard=planner.separators.hard_residual(planner.aux)
        angle_delta=float(np.max(abs(planner.aux[:,:,0]-planner.angle_reference)))
        nonlinear=planner.separators.nonlinear_residual(prediction,planner.aux,slacks)''',
                    '''        slacks=planner.raw.get_flat('sl')
        slack=float(slacks.max())
        hard,nonlinear,near_zero_audit=planner.separators.audit(prediction,planner.aux,slacks,distances)''')
        source=hook(source,'k_min,planner.active_walls,angle_delta,nonlinear,qp_iter',
                    'k_min,planner.active_walls,near_zero_audit,nonlinear,qp_iter')
        source=hook(source,"folder/'optimized_separators.npy'","folder/'optimized_duals.npy'")
        source=hook(source,'''                angle_trust_step_rad=ALPHA_STEP,alpha_regularization=ALPHA_WEIGHT,eta_regularization=ETA_WEIGHT,
                wall_l1=WALL_L1,wall_l2=WALL_L2,max_angle_step_rad=float(cycles[:,16].max()),
                angle_bound_excess_frames=int(np.count_nonzero(cycles[:,16]>ALPHA_STEP+1e-6)),''',
                    '''                dual_unit_norm_threshold=1e-3,dual_normal_norm_min=planner.separators.norm_min,
                dual_norm_error_peak=planner.separators.norm_error_peak,
                dual_nonnegative_violation_peak=planner.separators.nonnegative_violation_peak,
                dual_stationarity_residual_peak=planner.separators.stationarity_peak,
                dual_near_zero_norm_nodes=planner.separators.collapse_nodes,
                dual_near_zero_during_predicted_collision_nodes=planner.separators.collapse_contact_nodes,
                dual_all_multipliers_near_zero_nodes=planner.separators.near_zero_all_dual_nodes,
                wall_l1=WALL_L1,wall_l2=WALL_L2,''')
    runner=types.ModuleType('ablation_'+arm)
    runner.SUPPLEMENT=HERE
    exec(compile(source,str(FROZEN/'run_obca.py'),'exec'),runner.__dict__)
    if arm=='dual':
        runner.model_factory=dual_obca.model_factory
        runner.solver_factory=dual_obca.solver_factory
        runner.Separators=dual_obca.Separators
    return runner


def pin_serial():
    physical={}
    for cpu in sorted(os.sched_getaffinity(0),reverse=True):
        top=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        physical[(int((top/'physical_package_id').read_text()),int((top/'core_id').read_text()))]=cpu
    os.sched_setaffinity(0,list(physical.values())[:2])


def csv_rows(path,rows):
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(path,arm,case):
    m=read(path/'metrics.json')
    cycles=np.load(path/'cycles.npy')
    status=Counter(m['solver_status_counts'])
    acados_median,p95=np.quantile(cycles[1:,7],[.5,.95])
    return dict(case=case,arm=arm,success=m['success'],collision=m['collision'],
                timeout=m['timeout'],stop_s=m['stop_s'],status0=status['0']/sum(status.values()),
                status0_count=status['0'],solves=sum(status.values()),status4=status['4'],
                acados_median_ms=float(acados_median),acados_p95_ms=float(p95),
                obstacle_1ms_contacts=m['swept']['obstacle']['contact_samples_1ms'],
                corridor_1ms_contacts=m['swept']['original_boundary']['contact_samples_1ms'],
                min_obstacle_clearance_m=m['swept']['obstacle']['min_clearance_m'],
                min_corridor_clearance_m=m['swept']['original_boundary']['min_clearance_m'],
                physical_limit_violations=m['limits']['physical_limit_count'],
                minimum_predicted_sat_m=m['minimum_predicted_sat_m'],
                dual_normal_norm_min=m.get('dual_normal_norm_min'),
                dual_near_zero_norm_nodes=m.get('dual_near_zero_norm_nodes'),
                dual_all_multipliers_near_zero_nodes=m.get('dual_all_multipliers_near_zero_nodes'),
                dual_norm_error_peak=m.get('dual_norm_error_peak'),
                dual_stationarity_residual_peak=m.get('dual_stationarity_residual_peak'))


def run(outs,smoke):
    before=assert_frozen()
    frozen_protocol=read(FROZEN/'results'/'final'/'protocol.json')
    outs.mkdir(parents=True,exist_ok=True)
    pin_serial()
    runners={a:make_runner(a) for a in ARMS}
    cases=runners['angle'].cases()
    protocol=dict(frozen_hashes=before,gate_cases=frozen_protocol['gate_cases'],
                  cpu_affinity=sorted(os.sched_getaffinity(0)),solver='SQP_RTI',
                  dual_model='Zhang–Liniger–Borrelli signed distance with hard unit norm',
                  gate_injection='frozen identical search, topology and terminal SAT policy',
                  pairs='serial, compact then dual for each case',
                  source_sha={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                              for f in ('ablation_runner.py','dual_obca.py')})
    bench.dump(outs/'protocol.json',protocol)
    print('Serial CPU affinity',protocol['cpu_affinity'],flush=True)
    rows=[]
    for case in (('development_1',) if smoke else frozen_protocol['gate_cases']):
        for arm in ARMS:
            directory=outs/case/('obca' if arm=='angle' else 'dual')
            directory.mkdir(parents=True,exist_ok=True)
            if not (directory/'metrics.json').is_file():
                print('Starting',case,arm,flush=True)
                with (directory/'run.log').open('w',buffering=1) as log,redirect_stderr(log),redirect_stdout(log):
                    runners[arm].run(cases[case],outs,22 if smoke else None)
            row=summarize(directory,arm,case)
            rows.append(row)
            if not smoke and arm=='angle':
                prior=FROZEN/'results'/'final'/'gate1'/case/'obca'/'cycles.npy'
                old,new=np.load(prior),np.load(directory/'cycles.npy')
                cols=[i for i in range(old.shape[1]) if i!=7]
                np.testing.assert_array_equal(old[:,cols],new[:,cols])
            csv_rows(outs/'comparison.csv',rows)
            print(case,arm,'success',row['success'],'collision',row['collision'],
                  'acados P95',row['acados_p95_ms'],flush=True)
    total=[]
    for arm in ARMS:
        section=[r for r in rows if r['arm']==arm]
        folder='obca' if arm=='angle' else 'dual'
        times=np.concatenate([np.load(outs/r['case']/folder/'cycles.npy')[1:,7] for r in section])
        total.append(dict(arm=arm,count=len(section),success=sum(r['success'] for r in section),
                          collision=sum(r['collision'] for r in section),timeout=sum(r['timeout'] for r in section),
                          status0=sum(r['status0_count'] for r in section)/sum(r['solves'] for r in section),
                          status4=sum(r['status4'] for r in section),
                          acados_median_ms=float(np.median(times)),acados_p95_ms=float(np.quantile(times,.95)),
                          dual_near_zero_norm_nodes=sum(r['dual_near_zero_norm_nodes'] for r in section) if arm=='dual' else None))
    csv_rows(outs/'totals.csv',total)
    assert assert_frozen()==before


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--smoke',action='store_true')
    args=arg.parse_args()
    run(RESULTS/('ablation_smoke' if args.smoke else 'ablation'),args.smoke)
