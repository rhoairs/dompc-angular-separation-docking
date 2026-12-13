"""Frozen serial gate, paired benchmark, and replay comparison."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import traceback

import numpy as np

from obca_geometry import HERE, bench
from run_obca import cases, run


GATE_CASES=('development_1','development_2','A04','B05','C04','D04')
PREVIOUS=HERE.parent/'generalization_20261201'/'results'
MANIFESTS={'regression.json':'4616d35acbf19d55e3d28df18cf7236ad05092ccb946587fa8fcb6deb0360403',
           'benchmark.json':'03b744959191a4597b8ec0072244c5fed2bf49cf125ebfc952e273dbc4b68f84'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(results):
    for file,expected in MANIFESTS.items():
        if sha(HERE/file)!=expected:
            raise ValueError(f'Frozen manifest changed: {file}')
    build_files=('run_obca.py','compact_model.py','local_search.py','obca_geometry.py','obca_reeds_shepp.py','local_walls.py','run_protocol.py')
    sources={name:sha(HERE/name) for name in build_files}
    record=dict(manifests=MANIFESTS,sources=sources,gate_cases=GATE_CASES,p95_limit_ms=15,min_pooled_status0=.999,
                previous_runner_sha=sha(HERE.parent/'generalization_20261201'/'runner.py'))
    path=results/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(record)):
        raise RuntimeError('Current result folder belongs to an earlier code revision')
    bench.dump(path,record)


def percentiles(values):
    if len(values):
        return list(map(float,np.quantile(values,[.5,.95])))


def csv_rows(path,rows):
    with path.open('w',newline='') as file:
        table=csv.DictWriter(file,list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def load(results, key, arm='obca'):
    directory=results/key/arm
    return json.loads((directory/'metrics.json').read_text()), np.load(directory/'cycles.npy')


def task(options):
    scene,output=options
    directory=output/scene['id']/'obca'
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'metrics.json').exists():
        return scene['id'],'existing'
    with (directory/'run.log').open('w',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run(scene,output)
        except Exception:
            traceback.print_exc(file=log)
            raise
    return scene['id'],'complete'


def pin_serial():
    cores={}
    for cpu in sorted(os.sched_getaffinity(0),reverse=True):
        topology=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        cores[(int((topology/'physical_package_id').read_text()),
               int((topology/'core_id').read_text()))]=cpu
    original=os.sched_getaffinity(0)
    os.sched_setaffinity(0,list(cores.values())[:2])
    return original


def summarize_case(data,trace):
    status=Counter(data['solver_status_counts'])
    case=data['case']
    acados=percentiles(trace[1:,7])
    search=percentiles([event['search_ms'] for event in data['events']])
    grids=[a['dijkstra_ms'] for e in data['events'] for a in e['attempts'] if a['dijkstra_ms']>0]
    nonzero=sum(n for key,n in status.items() if key!='0')
    first_contacts=[v['first_contact_s'] for v in data['swept'].values() if v['first_contact_s'] is not None]
    return dict(case=case,success=data['success'],collision=data['collision'],stop_s=data['stop_s'],
                timeout=data['timeout'],stalled=bool(data['timeout'] and np.max(np.abs(trace[-100:,4]))<.05),
                final_error_m=float(np.linalg.norm(data['end_errors'][:2])),
                final_yaw_deg=float(np.rad2deg(data['end_errors'][2])),
                status0=status['0']/(status['0']+nonzero),status_0_count=status['0'],
                solve_count=status['0']+nonzero,status4=status['4'],
                within_limits=data['limits']['physical_limit_count']==0,minimum_actual_obstacle_m=data['swept']['obstacle']['min_clearance_m'],
                minimum_actual_original_boundary_m=data['swept']['original_boundary']['min_clearance_m'],
                min_clearance_lower_bound_m=min(value['continuous_interp_lower_bound_m'] for value in data['swept'].values()),
                first_contact_s=min(first_contacts) if first_contacts else None,
                minimum_predicted_sat_m=data['minimum_predicted_sat_m'],
                minimum_predicted_sat_after_injection_m=data['minimum_predicted_sat_after_injection_m'],
                min_predicted_sat_node=data['minimum_predicted_sat_node'],
                max_angle_step_rad=data['max_angle_step_rad'],
                angle_bound_excess_frames=data['angle_bound_excess_frames'],
                max_nonlinear_body_residual_m=data['max_nonlinear_body_residual_m'],
                max_nonlinear_body_residual_after_injection_m=data['max_nonlinear_body_residual_after_injection_m'],
                max_nominal_slack_m=data['max_nominal_slack_m'],max_hard_residual_m=data['max_hard_obstacle_residual_m'],
                acados_median_ms=acados[0],acados_p95_ms=acados[1],
                search_median_ms=search[0] if search else None,search_p95_ms=search[1] if search else None,
                dijkstra_max_ms=max(grids,default=None),dijkstra_p95_ms=percentiles(grids)[1] if grids else None,
                injections=len(data['injections']),searches=len(data['events']))


def serial_gate(all_cases, out):
    out.mkdir(parents=True,exist_ok=True)
    original=pin_serial()
    try:
        print('Gate 1, serial affinity',sorted(os.sched_getaffinity(0)),flush=True)
        rows=[]
        for name in GATE_CASES:
            print(*task((all_cases[name],out)),flush=True)
            rows.append(summarize_case(*load(out,name)))
            csv_rows(out/'comparison.csv',rows)
    finally:
        os.sched_setaffinity(0,original)
    blocking=[r['case'] for r in rows if not r['success'] or not r['within_limits'] or r['acados_p95_ms']>15.]
    pooled=sum(r['status_0_count'] for r in rows)/sum(r['solve_count'] for r in rows)
    decision=dict(pass_gate=not blocking and pooled>=.999,blocking_cases=blocking,
                  status0_gate_pass=pooled>=.999,pooled_status0=pooled,
                  criteria='All six complete collision-free with actual limits respected; pooled status 0 at least 99.9%; each serial acados P95 at most 15 ms.',
                  results=rows)
    bench.dump(out/'decision.json',decision)
    print('Gate 1 pass:',decision['pass_gate'],'blocking:',blocking,flush=True)
    return decision


def aggregate(entries):
    result=[]
    for group in ('A','B','C','D','total'):
        for arm in ('official','general','obca'):
            cohort=[(m,t) for m,t in entries if m['arm']==arm and (group=='total' or m['group']==group)]
            successes=[m for m,_ in cohort if m['success']]
            status=Counter()
            for m,_ in cohort:
                status.update(m['solver_status_counts'])
            def mean(key):
                return float(np.mean([m[key] for m in successes])) if successes else None
            result.append(dict(group=group,arm=arm,n=len(cohort),success=len(successes),
                               collision=sum(m['collision'] for m,_ in cohort),timeout=sum(m['timeout'] for m,_ in cohort),
                               stalled=sum(bool(m['timeout'] and np.max(abs(t[-100:,4]))<.05) for m,t in cohort),
                               success_stop_s=mean('stop_s'),success_steer_rms_rad=mean('steering_rms_rad'),
                               success_steer_rate_rms_rad_s=mean('steering_rate_rms_rad_s'),
                               status0=status['0']/sum(status.values()),status4=status['4'],
                               search_ms=percentiles([e['search_ms'] for m,_ in cohort for e in m['events']]),
                               acados_ms=percentiles(np.concatenate([t[1:,7] for _,t in cohort]))))
    return result


def exact_comparison(parallel,serial,name):
    a,ta=load(parallel,name)
    b,tb=load(serial,name)
    ignore={'search_ms','dijkstra_ms','elapsed_wall_s'}
    def stable(value):
        if isinstance(value,dict):
            return {k:stable(v) for k,v in value.items() if k not in ignore}
        if isinstance(value,list):
            return [stable(v) for v in value]
        return value
    columns=[i for i in range(ta.shape[1]) if i!=7]
    auxfile=Path(name)/'obca'/'optimized_separators.npy'
    states_same=np.array_equal(ta[:,columns],tb[:,columns],equal_nan=True)
    separators_same=np.array_equal(np.load(parallel/auxfile),np.load(serial/auxfile),equal_nan=True)
    return dict(case=name,absolute_cycle_match=states_same,separators_match=separators_same,
                events_match=stable(a['events'])==stable(b['events']),
                same_result=(a['success'],a['stop_s'],a['collision'])==(b['success'],b['stop_s'],b['collision']),
                serial=summarize_case(b,tb))


def benchmark(all_cases,output,workers):
    entries=[c for c in all_cases.values() if c['group'] in 'ABCD' and len(c['group'])==1]
    assert len(entries)==20
    stage=output/'parallel'
    stage.mkdir(parents=True,exist_ok=True)
    options=[(case,stage) for case in entries]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for result in pool.map(task,options):
            print(*result,flush=True)
    all_metrics=[]
    changes=[]
    for case in entries:
        key=case['id']
        official,prior,now=load(PREVIOUS/'benchmark',key,'official'),load(PREVIOUS/'benchmark',key,'general'),load(stage,key)
        all_metrics.extend((official,prior,now))
        row=summarize_case(*now)
        row.update(official_success=official[0]['success'],previous_success=prior[0]['success'])
        changes.append(row)
    csv_rows(output/'comparison.csv',aggregate(all_metrics))
    csv_rows(output/'paired_changes.csv',changes)
    original=pin_serial()
    try:
        replays=[]
        for key in GATE_CASES[2:]:
            print('Serial Gate 2 replay',*task((all_cases[key],output/'serial')),flush=True)
            replays.append(exact_comparison(stage,output/'serial',key))
        bench.dump(output/'determinism.json',replays)
    finally:
        os.sched_setaffinity(0,original)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--gate1-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    protocol(args.output)
    all_cases=cases()
    decision=serial_gate(all_cases,args.output/'gate1')
    if decision['pass_gate'] and not args.gate1_only:
        benchmark(all_cases,args.output/'gate2',args.workers)
