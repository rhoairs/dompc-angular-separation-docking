"""Cartesian supporting planes for the existing finite corridor side boundaries."""
import json
import numpy as np
from scipy.spatial import cKDTree
from layout import official_boundaries
from run import OUT,corners
from schedule import embedding

COUNT=8
MARGIN=.085


def group_planes(poly,car,body_axes):
    segments=np.diff(poly,axis=0)
    n=np.column_stack([segments[:,1],-segments[:,0]])
    norm=np.linalg.norm(n,axis=1)
    n=n[norm>1e-9]/norm[norm>1e-9,None]
    convex_axes=np.broadcast_to(np.vstack((n,-n)),(len(car),2*len(n),2))
    vectors=(poly[None,None]-car[:,:,None]).reshape(len(car),-1,2)
    vectors/=np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-10)
    candidates=np.concatenate([body_axes,-body_axes,convex_axes,vectors],axis=1)
    b=np.einsum("pi,nai->npa",poly,candidates).min(axis=1)
    g=b-np.einsum("npi,nai->npa",car,candidates).max(axis=1)
    t=np.arange(len(car))
    idx=g.argmax(axis=1)
    return np.column_stack([candidates[t,idx],b[t,idx]-MARGIN]),g[t,idx]


def chart(witness_id):
    here=OUT/"witness"/witness_id
    assert json.loads((here/"metrics.json").read_text())["geometry_eligible"]
    a=np.genfromtxt(here/"trajectory.csv",delimiter=",",names=True)
    keep=(a["t"]>=31.) & ((np.arange(len(a))%3)==0)
    reference=np.column_stack([a[k][keep] for k in ("x","y","phi")])
    car=corners(reference)
    c,s=np.cos(reference[:,2]),np.sin(reference[:,2])
    bases=np.stack([np.column_stack([c,s]),np.column_stack([-s,c])],axis=1)
    candidates=[]
    gaps=[]
    edges=official_boundaries()
    for side in edges:
        for i in range(500,len(side)-1,7):
            v=side[i:min(i+8,len(side))]
            p,g=group_planes(v,car,bases)
            candidates.append(p)
            gaps.append(g)
    p=np.stack(candidates,axis=1)
    score=np.stack(gaps,axis=1)
    choose=np.argsort(score,axis=1)[:,:COUNT]
    planes=p[np.arange(len(reference))[:,None],choose].copy()
    min_score=float(score.min())
    if min_score<MARGIN:
        raise ValueError(f"Inactive blocks orientation is not separable by chosen bound: {min_score}")
    np.savez_compressed(here/"aisle_planes.npz",reference=reference,planes=planes,
                        plane_block_index=choose,minimum_gaps=score.min(axis=1))
    tree=cKDTree(embedding(reference))

    def select(q,planner):
        neutral=np.zeros((len(q),COUNT,3))
        neutral[:,:,2]=1.
        if planner.path.is_segment_forward():
            return neutral
        closest=tree.query(embedding(q))[1]
        result=planes[np.maximum.accumulate(closest)].copy()
        # Exact boundary segments are already audited on the whole trajectory;
        # activate the extra Cartesian chart as the vehicle nears the final bend.
        far=np.linalg.norm(q[:,:2]-planner.goal_state[:2],axis=1)>14.
        result[far]=neutral[far]
        return result

    return select


def docking_tube(witness_id,half_gap=.23):
    """Use a verified local convex corridor with a narrow docking end."""
    here=OUT/"witness"/witness_id
    source=np.genfromtxt(here/"trajectory.csv",delimiter=",",names=True)
    q=np.column_stack([source[k] for k in ("x","y","phi")])
    q=q[(source["t"]>=36.)&(np.arange(len(q))%2==0)]
    tree=cKDTree(embedding(q))
    normal=np.column_stack([-np.sin(q[:,2]),np.cos(q[:,2])])
    center=np.sum(normal*q[:,:2],axis=1)
    distance=np.linalg.norm(q[:,:2]-q[-1,:2],axis=1)
    blend=np.clip((distance-.18)/.83,0.,1.)
    from run import HALF
    width=HALF+.045+(half_gap-.045)*blend
    pos=np.column_stack((normal,center+width))
    neg=np.column_stack((-normal,-center+width))
    exact=np.stack((pos,neg),axis=1)
    np.savez_compressed(here/"docking_tube.npz",poses=q,planes=exact,width=width,nominal_extra=half_gap)

    def select(poses,planner):
        neutral=np.zeros((len(poses),2,3))
        neutral[:,:,2]=1.
        if planner.path.is_segment_forward():
            return neutral
        ids=tree.query(embedding(poses))[1]
        selected=exact[np.maximum.accumulate(ids)].copy()
        enabled=(np.linalg.norm(poses[:,:2]-planner.goal_state[:2],axis=1)<8.6)
        return np.where(enabled[:,None,None],selected,neutral)
    return select
