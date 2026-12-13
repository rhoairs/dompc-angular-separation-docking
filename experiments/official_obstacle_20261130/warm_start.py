"""A matched numerical warm start for the two SQP-RTI comparison arms."""
import json
from scipy.spatial import cKDTree
import numpy as np
from run import OUT
from schedule import embedding


def load_warm_start(case):
    key=case.get("witness_id",case["id"])
    loc=OUT/"witness"/key
    assert json.loads((loc/"metrics.json").read_text())["geometry_eligible"]
    trace=np.genfromtxt(loc/"trajectory.csv",delimiter=",",names=True)
    start=np.flatnonzero((trace["t"]>=35.) & (trace["v"]<0))[0]
    a=trace[start:]
    traj=np.column_stack([a[k] for k in ("x","y","phi","v","delta")])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(traj[:,:2],axis=0),axis=1))]
    _,unique_index=np.unique(arc,return_index=True)
    t=a["t"]
    nearest=cKDTree(embedding(traj))

    def guess(planner):
        current=planner.x0_dead_time.copy()
        if planner.path.is_segment_forward() or planner.x0[5]<53. or np.linalg.norm(current[:2]-planner.goal_state[:2])>9.5:
            return None
        index=nearest.query(embedding(current[None,:]))[1][0]
        a0=arc[index]
        tau=np.linspace(0.,planner.Tf,planner.N+1)
        speed_difference=np.clip(abs(current[3])-abs(traj[index,3]),-.5,2.)
        advance=.38*(1.-np.exp(-tau/.38))*speed_difference
        steps=t[index]+tau
        guide_arc=np.interp(steps,t,arc)+advance
        guide_arc=np.minimum(arc[-1],np.maximum.accumulate(guide_arc))
        warm=np.column_stack([np.interp(guide_arc,arc[unique_index],xyz[unique_index]) for xyz in traj.T])
        warm[:,2]+=float(np.round((current[2]-warm[0,2])/(2*np.pi)))*2*np.pi
        blend=np.exp(-tau/.44)
        target=warm.copy()
        warm+=(current[:5]-warm[0])*blend[:,None]
        s=np.minimum(float(planner.references.theta_f),current[5]+guide_arc-a0)
        states=np.column_stack((warm,s))
        states[0]=current
        dt=planner.Tf/planner.N
        controls=np.column_stack((np.diff(states[:,3])/dt,np.diff(states[:,4])/dt,np.diff(states[:,5])/dt))
        controls=np.clip(controls,[-5.,-1.,0.],[5.,1.,10.])
        return states,controls,target
    return guess
