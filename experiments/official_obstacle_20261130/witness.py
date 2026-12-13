"""Delayed bicycle-plant witness independent of the obstacle-controller solve."""
import argparse
import csv
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from dompc_rl import native
from layout import audit, frame, vertices_for_rows
from run import HERE, OUT, DIMS, DT, BUFFER, DEADLINE, dump, goal_errors, make_reference


def witness(candidate,record):
    baseline=np.genfromtxt(OUT/"original"/"trajectory.csv",delimiter=",",names=True)
    cut=record["cut"]
    t_old=baseline["t"][:cut+1]
    wanted=min(.64,abs(float(baseline["v"][cut])))
    scale_end=abs(baseline["v"][cut])/wanted
    ratio=(t_old-(t_old[-1]-5.))/5.
    clip=np.clip(ratio,0.,1.)
    scale=1.+(scale_end-1)*clip**2*(3.-2.*clip)
    retimed=cumulative_trapezoid(scale,t_old,initial=0.)
    prefix_speed=baseline["v"][:cut+1]/scale
    prefix_delta=baseline["delta"][:cut+1]
    bpy=BSpline(record["knots"],record["coeffs"],record["degree"])
    x=np.linspace(bpy.t[0],0.,5001)
    y,d1,d2=[bpy.derivative(k)(x) for k in range(3)]
    arc=np.r_[0.,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]
    delta=np.arctan(-DIMS["wb"]*d2/(1+d1*d1)**1.5)
    speed=np.minimum(np.minimum(.64,.85/np.maximum(np.abs(np.gradient(delta,arc)),1e-8)),
                     np.sqrt(.80*np.maximum(arc[-1]-arc,0.)))
    speed[0]=wanted
    for i in range(1,len(speed)):
        speed[i]=min(speed[i],np.sqrt(speed[i-1]**2+1.0*(arc[i]-arc[i-1])))
    for i in range(len(speed)-2,-1,-1):
        speed[i]=min(speed[i],np.sqrt(speed[i+1]**2+1.0*(arc[i+1]-arc[i])))
    if abs(speed[0]-wanted)>.005:
        raise ValueError("Cannot join speed without discontinuity")
    suffix=retimed[-1]+np.r_[0.,np.cumsum(2*np.diff(arc)/(speed[1:]+speed[:-1]))]
    coords=np.r_[retimed[:-1],suffix]
    velocity=np.r_[prefix_speed[:-1],-speed]
    goal,_,track=frame()
    native.EXP=HERE/"native"/"witness"
    native.configure_native("external")
    plant,_=native.make_vehicle([track["x"][0],track["y"][0],track["phi"][0],0.,0.],prefix=False)
    steps=round((suffix[-1]+4.)/DT)
    arr=np.zeros((steps+1,7))
    arr[0,1:5]=plant.x0
    lag=len(plant.a_shift)
    for i in range(1,steps+1):
        t=i*DT
        future=(i+lag)*DT
        prev,nxt=np.interp([future-DT,future],coords,velocity)
        midpoint=future-DT/2
        if midpoint<retimed[-1]:
            applied_idx=min(cut,np.searchsorted(retimed,midpoint,side="left"))
            command=prefix_delta[applied_idx]
        else:
            command=np.interp(midpoint,suffix,delta)
        plant.integrate(float((nxt-prev)/DT),float(command),t,False,False)
        arr[i]=[t,*plant.x0,*plant.u0]
    name=candidate["id"]
    folder=OUT/"witness"/name
    folder.mkdir(parents=True,exist_ok=True)
    np.savetxt(folder/"trajectory.csv",arr,delimiter=",",header="t,x,y,phi,v,a,delta",comments="")
    ge=np.array([goal_errors(q,goal) for q in arr[:,1:4]])
    cond=(np.abs(ge)<[.05,.05,np.deg2rad(2)]).all(axis=1)&(abs(arr[:,4])<.05)
    successful_samples=np.flatnonzero(np.convolve(cond,np.ones(301,dtype=int),mode="valid")==301)
    act=physical_metrics(arr[:,4],arr[:,5],arr[:,6])
    spatial=audit(arr[:,0],arr[:,1:4],arr[:,4]<-1e-4,candidate["verts"])
    good=all(z["continuous_interp_lower_bound_m"]>=BUFFER for z in spatial.values())
    success=good and bool(successful_samples.size) and act["physical_limit_count"]==0
    res=dict(**spatial,**act,geometry_eligible=success,settled_time_s=(
             float(arr[successful_samples[0]+300,0]) if successful_samples.size else None),
             terminal_error=ge[-1].tolist(),case=name)
    dump(folder/"metrics.json",res)
    print(name,res,flush=True)
    return success


def physical_metrics(v,a,d):
    rate=np.r_[0.,np.diff(d)/DT]
    al=v*v*np.tan(d)/DIMS["wb"]
    data=np.stack([v,a,d,rate,al])
    limits=np.array([10.,5.,.6,1.,2.])
    violation=(abs(data)>limits[:,None]+1e-4).sum(axis=1)
    return dict(physical_limit_count=int(violation.sum()),limit_counts=violation.tolist(),
                peaks=np.max(abs(data),axis=1).tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate")
    a=p.parse_args()
    candidate=json.loads((OUT/"cases"/f"{a.candidate}.json").read_text())
    if "graph_file" in candidate:
        graph=json.loads((OUT/candidate["graph_file"]).read_text())
    else:
        graph=json.loads((OUT/"witness_graphs.json").read_text())[candidate["graph"]]
    witness(candidate,graph)
