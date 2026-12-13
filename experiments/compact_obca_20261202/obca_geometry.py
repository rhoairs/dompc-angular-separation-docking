"""Map and footprint geometry shared by prechecks and both control arms."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'official_obstacle_20261130'))
import run as bench
from layout import Obstacles, SideLines, evaluate_gap, sweep

with np.load(bench.EXPORT/'scenario.npz') as track_file:
    TRACK = {key:track_file[key] for key in track_file.files}
NATIVE_GOAL = TRACK['goal_pose']
GEOMETRY = [bench.FRONT,bench.REAR,bench.HALF,bench.DIMS['wb'],bench.DIMS['delta_max']]


def rect(center, size, yaw):
    corners=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*np.array(size)/2
    c,s=np.cos(yaw),np.sin(yaw)
    return corners@np.array([[c,s],[-s,c]])+center


def transform_poses(poses, case):
    poses=np.asarray(poses).copy()
    mirror=case.get('mirror',False)
    scale=case.get('scale',1.)
    poses[...,:2] *= [(-1 if mirror else 1)*scale,scale]
    if mirror:
        poses[...,2] = np.pi-poses[...,2]
    return poses


def map_data(case):
    k0=np.r_[np.zeros(50),np.full(50,.2),np.full(100,-.2),np.full(50,.2),np.zeros(50),
              np.full(100,-.2),np.full(100,.2),np.zeros(50),np.full(50,.2)]
    s0=TRACK['s']; scale=case.get('scale',1.)
    mirror=case.get('mirror',False)
    if scale==1. and not mirror:
        return dict(s=s0.copy(), x=TRACK['x'],y=TRACK['y'],phi=TRACK['phi'],kappa=k0,
                    directions=np.arange(len(s0))<300,lo=TRACK['border_min'],hi=TRACK['border_max'])
    s=np.arange(round(s0[-1]*scale/.1)+1)*.1
    def interp(v): return np.interp(s,s0*scale,v)
    xyh=transform_poses(np.column_stack([interp(TRACK[k]) for k in ('x','y','phi')]),case)
    lo,hi=interp(TRACK['border_min'])*scale,interp(TRACK['border_max'])*scale
    if mirror:
        lo,hi=-hi,-lo
    return dict(s=s,x=xyh[:,0],y=xyh[:,1],phi=xyh[:,2],kappa=interp(k0)*(-1 if mirror else 1)/scale,
                directions=s<30*scale,lo=lo,hi=hi)


def walls_for(m):
    center=np.column_stack([m['x'],m['y']]); norm=np.column_stack([-np.sin(m['phi']),np.cos(m['phi'])])
    return center[None]+np.stack([m['lo'],m['hi']])[...,None]*norm


class Collision:
    def __init__(self, vertices, map_values):
        self.boxes = np.array(vertices,dtype=float)
        self.obstacles = [Obstacles([b]) for b in self.boxes]
        self.walls = walls_for(map_values)
        changes=np.flatnonzero(np.diff(map_values['directions']))
        self.switch=int(changes[-1]) if len(changes) else 0
        raw=[self.walls, self.walls] if not len(changes) else [self.walls[:,:self.switch+1], self.walls[:,self.switch:]]
        self.parts=[]
        for sides in raw:
            segments=np.concatenate([np.stack([m[:-1],m[1:]],axis=1) for m in sides])
            self.parts.append((segments,segments.min(axis=1),segments.max(axis=1)))

    def sat(self,q):
        return np.column_stack([o.gaps(q[:,:3]).ravel() for o in self.obstacles])

    def box_distance(self,q):
        return np.min(np.stack([o.distance(q[:,:3]) for o in self.obstacles]),axis=0)

    def wall_distance(self, q, final):
        result=np.ones(len(q))
        for phase in (False,True):
            ids=np.flatnonzero(final==phase)
            segments,lows,highs=self.parts[int(phase)]
            for batch in np.array_split(ids,max(1,len(ids)//210)):
                if not len(batch): continue
                lowest=q[batch,:2].min(axis=0)-5
                highest=q[batch,:2].max(axis=0)+5
                selected=np.all((highs>=lowest)&(lows<=highest),axis=1)
                if selected.any():
                    result[batch]=SideLines(segments[selected]).distance(q[batch,:3])
        return result

    def swept(self,t,pose,final):
        ts, q, motion=sweep(t,pose)
        phase=final[np.clip(np.searchsorted(t,ts,side='right')-1,0,len(t)-1)]
        obs=np.concatenate([self.box_distance(c) for c in np.array_split(q,1+len(q)//2500)])
        return {'obstacle':evaluate_gap(ts,q,motion,obs),
                'original_boundary':evaluate_gap(ts,q,motion,self.wall_distance(q,phase))}


def support_axes(q, boxes):
    """All signed SAT candidates and their exact projected separations."""
    c,s=np.cos(q[:,2]),np.sin(q[:,2]); cars=bench.corners(q)
    n=len(q); m=len(boxes)
    car_axes=np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)
    edge=boxes[:,1:3]-boxes[:,:2]
    edge /= np.linalg.norm(edge,axis=-1,keepdims=True)
    axes=np.concatenate((np.broadcast_to(car_axes[:,None],(n,m,2,2)),
                         np.broadcast_to(edge[None],(n,m,2,2))),axis=2)
    axes=np.concatenate((axes,-axes),axis=2)
    b=np.einsum('nmki,mvi->nmkv',axes,boxes).min(axis=-1)
    gap=b-np.einsum('nmki,nvi->nmkv',axes,cars).max(axis=-1)
    best=gap.argmax(axis=-1)
    idx=(np.arange(n)[:,None],np.arange(m)[None,:],best)
    return np.concatenate((axes[idx],b[idx][...,None]),axis=-1),gap[idx]

