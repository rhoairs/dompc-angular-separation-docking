"""Select per-node convex obstacle half-planes."""
import json
import numpy as np
from scipy.spatial import cKDTree
from run import BUFFER, OUT, corners


def embedding(q):
    return np.column_stack((q[:,:2],1.4*np.cos(q[:,2]),1.4*np.sin(q[:,2])))


def supports(box,poses):
    car=corners(poses)
    edge=np.roll(box,-1,axis=0)-box
    wall_axes=np.column_stack((edge[:,1],-edge[:,0]))
    wall_axes/=np.linalg.norm(wall_axes,axis=-1)[:,None]
    cp,sp=np.cos(poses[:,2]),np.sin(poses[:,2])
    body_axes=np.stack([np.column_stack([cp,sp]),np.column_stack([-sp,cp])],axis=1)
    pair=(box[None,None]-car[:,:,None]).reshape(len(car),-1,2)
    pair/=np.maximum(np.linalg.norm(pair,axis=-1,keepdims=True),1e-12)
    choices=np.concatenate([body_axes,-body_axes,np.broadcast_to(wall_axes,(len(car),4,2)),pair],axis=1)
    wall_min=np.einsum("pi,nai->npa",box,choices).min(axis=1)
    score=wall_min-np.einsum("npi,nai->npa",car,choices).max(axis=1)
    idx=score.argmax(axis=1)
    i=np.arange(len(car))
    return np.column_stack((choices[i,idx],wall_min[i,idx]-BUFFER)),score[i,idx]


def load_schedule(case):
    loc=OUT/"witness"/case.get("witness_id",case["id"])
    verdict=json.loads((loc/"metrics.json").read_text())
    if not verdict["geometry_eligible"]:
        raise RuntimeError("Cartesian comparison requires a verified witness")
    g=np.genfromtxt(loc/"trajectory.csv",delimiter=",",names=True)
    guide=np.column_stack([g[k] for k in ("x","y","phi")])
    box=np.asarray(case["verts"])
    planes,gap=supports(box,guide)
    assert float(gap.min())>=BUFFER-1e-7
    tree={}
    for forward in (True,False):
        ids=np.flatnonzero((g["v"]>=-1.e-4)==forward)
        tree[forward]=(ids,cKDTree(embedding(guide[ids])))
    np.savez_compressed(loc/"support_planes.npz",guide=guide,planes=planes,projection_gap=gap)
    mode=case.get("schedule","guide")

    def select(q,planner):
        ids,spatial=tree[planner.path.is_segment_forward()]
        indexes=ids[spatial.query(embedding(q))[1]]
        preferred=planes[np.maximum.accumulate(indexes)]
        if mode=="guide":
            return preferred
        if mode=="adaptive":
            old,safe_gap=supports(box,q[:,:3])
            far=safe_gap>.105
            preferred[far]=old[far]
            return preferred
        raise ValueError(mode)

    return select
