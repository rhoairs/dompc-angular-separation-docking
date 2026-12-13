"""Local four-corner constraints against nearby finite original wall segments."""
import math

import numpy as np
from numba import njit

from obca_geometry import GEOMETRY

SLOTS=2
MARGIN=.035
NEAR=.30


@njit(cache=True)
def min_car_support(x,y,axis_a,axis_b,car_a,car_b,geometry):
    pa=axis_a*car_a+axis_b*car_b
    pb=-axis_a*car_b+axis_b*car_a
    front,rear,half,_,_=geometry
    return x*axis_a+y*axis_b+min(-rear*pa,front*pa)-half*abs(pb)


@njit(cache=True)
def wall_planes(poses,walls,geometry):
    planes=np.zeros((len(poses),SLOTS,3))
    planes[:,:,2]=1.
    # Ignore k=0. The actual measurement is fixed and audited separately.
    for k in range(1,len(poses)):
        x,y,heading=poses[k,:3]
        c,s=math.cos(heading),math.sin(heading)
        for side in range(SLOTS):
            closest=NEAR
            for ax,ay,bx,by,nx,ny in walls[side]:
                if abs(nx)+abs(ny)<.5:
                    continue
                # A fast slice in body coordinates rejects finite segments whose
                # projections cannot meet the footprint's local clearance band.
                a_long=(ax-x)*c+(ay-y)*s
                b_long=(bx-x)*c+(by-y)*s
                if min(a_long,b_long)>geometry[0]+NEAR or max(a_long,b_long)<-geometry[1]-NEAR:
                    continue
                a_lat=-(ax-x)*s+(ay-y)*c
                b_lat=-(bx-x)*s+(by-y)*c
                if min(a_lat,b_lat)>geometry[2]+NEAR or max(a_lat,b_lat)<-geometry[2]-NEAR:
                    continue
                # Unit SAT axes of the finite segment and the body rectangle.
                # On collision break ties towards the nominal interior side.
                best=-np.inf
                best_x,best_y,best_support=0.,0.,0.
                for i in range(6):
                    dx,dy=(nx,ny) if i==0 else (-nx,-ny) if i==1 else (c,s) if i==2 else (-c,-s) if i==3 else (-s,c) if i==4 else (s,-c)
                    support=max(dx*ax+dy*ay,dx*bx+dy*by)
                    gap=min_car_support(x,y,dx,dy,c,s,geometry)-support
                    opposite=dx*nx+dy*ny < -1e-7
                    if opposite and gap<0.:
                        continue
                    if gap>best:
                        best,best_x,best_y,best_support=gap,dx,dy,support
                if best<closest:
                    closest=best
                    planes[k,side,0]=best_x
                    planes[k,side,1]=best_y
                    planes[k,side,2]=-best_support-MARGIN
    return planes


class LocalWalls:
    def __init__(self, collision, track):
        # Only the last native segment is an exit corridor. Neither arc length
        # nor vehicle corner crossing gates a plane; finite geometry does.
        first=collision.switch
        wall=collision.walls[:,first:]
        centers=np.column_stack((track['x'],track['y']))[first:]
        a,b=wall[:,:-1],wall[:,1:]
        line=b-a
        norms=np.linalg.norm(line,axis=-1)
        normal=np.stack((-line[...,1],line[...,0]),axis=-1)
        normal=np.divide(normal,norms[...,None],out=np.zeros_like(normal),where=norms[...,None]>0)
        center=.5*(centers[:-1]+centers[1:])
        sign=np.einsum('msi,msi->ms',normal,center[None]-a)
        normal*=np.where(sign[...,None]<0.,-1.,1.)
        self.walls=np.ascontiguousarray(np.concatenate((a,b,normal),axis=-1))
        self.geometry=np.array(GEOMETRY)

    def select(self, poses):
        return wall_planes(poses,self.walls,self.geometry).reshape(len(poses),-1)
