import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from search import HybridAStar

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"official_obstacle_20261130"))
from layout import frame, official_boundaries, Obstacles, boundary_gap
from run import FRONT, REAR, HALF, DIMS

def cases():
    square=np.array(json.loads((HERE.parent/"official_obstacle_20261130/results/cases/outside_01_refit_rate_only.json").read_text())["verts"])
    goal,_,_=frame()
    c,s=np.cos(goal[2]),np.sin(goal[2])
    other=(np.array([4.1,0.])+np.array([[-.12,-.18],[.12,-.18],[.12,.18],[-.12,.18]]))@np.array([[c,s],[-s,c]])+goal[:2]
    return goal,square,other
if __name__=="__main__":
    goal,*boxes=cases()
    p=HERE.parent/"status4_solver_20261201/results/soft_equal_b05_online/trajectory.csv"
    data=np.genfromtxt(p,delimiter=",",names=True)
    for i,box in enumerate(boxes):
        planner=HybridAStar(box,official_boundaries(),[FRONT,REAR,HALF,DIMS['wb'],.6])
        if i==0:
            planner.solve(np.r_[goal,0.,0.,0.],goal,1.)
        obs=Obstacles([box])
        if '--actual-trigger' in sys.argv:
            events = [json.loads(line.removeprefix('SEARCH ')) for line in
                      (HERE/f'scene{i+1}_single.log').read_text().splitlines() if line.startswith('SEARCH ')]
            chosen = [(e['t_s'],np.array(e['delayed_state'])) for e in events if e['trigger']=='early']
        else:
            times = [39,40] if os.environ.get('NUMBA_DISABLE_JIT')=='1' else [34,35,36,37,38,39,40,41,42]
            chosen = [(t,np.array([data[t*100][k] for k in ("x","y","phi","v","delta","theta")])) for t in times]
        for t,q in chosen:
            started=time.perf_counter()
            path,n=planner.solve(q,goal,45. if '--actual-trigger' in sys.argv else 38.,bool(i))
            print(i+1,t,round(np.linalg.norm(q[:2]-box.mean(axis=0)),2),n,round((time.perf_counter()-started)*1000,2),None if path is None else (path[-1,5],obs.gaps(path[:,:3]).min(),boundary_gap(path[:,:3],np.ones(len(path),bool)).min()),flush=True)
