"""Geometry and obstacle evaluation for the official vehicle footprint."""
import numpy as np
from run import EXPORT, FRONT, REAR, HALF, CORNERS, corners

RADIUS=np.max(np.linalg.norm(CORNERS,axis=1))
TOL=1e-10


def frame():
    d=np.load(EXPORT/"scenario.npz")
    pose=d["goal_pose"]
    yaw=pose[2]
    c,s=np.cos(yaw),np.sin(yaw)
    BASIS=np.array([[-c,s],[-s,-c]]) # local x = reverse, local y = left of reverse
    return pose,BASIS,d


def local_poses(poses):
    dest,B,_=frame()
    local=(poses[:,:2]-dest[:2])@B
    angle=np.unwrap(poses[:,2]-dest[2])
    return np.column_stack([local,angle+np.pi])


def world_points(p):
    dest,B,_=frame()
    return np.asarray(p)@B.T+dest[:2]


def make_square(cx,cy,length,width):
    return world_points(np.array([[cx-length/2,cy-width/2],[cx+length/2,cy-width/2],
                    [cx+length/2,cy+width/2],[cx-length/2,cy+width/2]]))


def vertices_for_rows(rows):
    return np.column_stack([rows[k] for k in ("x","y","phi")])


def point_segments(points,segments):
    a=segments[:,0]
    d=segments[:,1]-a
    dist=points[:,:,None,:]-a[None,None,:,:]
    f=np.clip(np.einsum("npsi,si->nps",dist,d)/np.sum(d*d,axis=-1),0.,1.)
    return np.min(np.sum((dist-f[...,None]*d)**2,axis=-1),axis=1)


class Obstacles:
    def __init__(self,polygons):
        self.polygons=np.asarray(polygons)
        es=np.roll(self.polygons,-1,axis=1)-self.polygons
        norms=np.column_stack((es[0,:,1],-es[0,:,0]))
        self.axes=norms[:2]/np.linalg.norm(norms[:2],axis=1)[:,None]
        self.proj=self.polygons@self.axes.T

    def gaps(self,poses):
        q=corners(poses)
        ph=poses[:,2]
        cs,sn=np.cos(ph),np.sin(ph)
        pose_axes=np.stack((np.column_stack([cs,sn]),np.column_stack([-sn,cs])),axis=1)
        box_proj=np.einsum("opi,nai->nopa",self.polygons,pose_axes)
        car_center=np.einsum("ni,nai->na",poses[:,:2],pose_axes)
        g=np.maximum(box_proj.min(axis=2)-car_center[:,None]-[FRONT,HALF],
                     car_center[:,None]+[-REAR,-HALF]-box_proj.max(axis=2))
        q_pr=q@self.axes.T
        go=np.maximum(self.proj.min(axis=1)-q_pr.max(axis=1)[:,None],
                      q_pr.min(axis=1)[:,None]-self.proj.max(axis=1))
        return np.maximum(g.max(axis=2),go.max(axis=2))

    def distance(self,poses):
        assert len(self.polygons)==1
        q=corners(poses)
        p=self.polygons[0]
        edges=np.stack([p,np.roll(p,-1,axis=0)],axis=1)
        a=point_segments(q,edges).min(axis=1)
        cs,sn=np.cos(poses[:,2]),np.sin(poses[:,2])
        rx=p[None,:,0]-poses[:,0,None]
        ry=p[None,:,1]-poses[:,1,None]
        local=np.stack((cs[:,None]*rx+sn[:,None]*ry,-sn[:,None]*rx+cs[:,None]*ry),axis=-1)
        b=np.sum((local-np.clip(local,[-REAR,-HALF],[FRONT,HALF]))**2,axis=-1).min(axis=1)
        g=self.gaps(poses)[:,0]
        return np.where(g<=TOL,g,np.sqrt(np.minimum(a,b)))


class SideLines:
    """Distances to the original, active polyline boundaries with open ends."""
    def __init__(self,lines):
        pairs=np.concatenate([np.stack([p[:-1],p[1:]],axis=1) for p in lines])
        valid=np.linalg.norm(pairs[:,1]-pairs[:,0],axis=1)>TOL
        self.pairs=pairs[valid]
        self.edges=self.pairs[:,1]-self.pairs[:,0]
        self.length2=np.sum(self.edges**2,axis=1)
        self.normal=np.column_stack((self.edges[:,1],-self.edges[:,0]))/np.sqrt(self.length2[:,None])

    def distance(self,poses):
        poses=np.atleast_2d(poses)
        us=np.column_stack((np.cos(poses[:,2]),np.sin(poses[:,2])))
        vs=np.column_stack((-us[:,1],us[:,0]))
        axes=np.stack([us,vs],axis=1)
        local=np.einsum("nspi,nai->nspa",self.pairs[None]-poses[:,None,None,:2],axes)
        lower,upper=[-REAR,-HALF],[FRONT,HALF]
        sep=np.maximum(local.min(axis=2)-upper,lower-local.max(axis=2)).max(axis=-1)
        car=corners(poses)
        signed=np.einsum("nspi,si->nsp",car[:,None]-self.pairs[None,:,0,None],self.normal)
        gap=np.maximum(sep,np.maximum(signed.min(axis=2),-signed.max(axis=2)))
        d=car[:,None]-self.pairs[None,:,0,None]
        proj=np.clip(np.einsum("nspi,si->nsp",d,self.edges)/self.length2[:,None],0,1)
        dist_corner=np.sum((d-proj[...,None]*self.edges[None,:,None])**2,axis=-1).min(axis=2)
        dist_wall=np.sum((local-np.clip(local,lower,upper))**2,axis=-1).min(axis=2)
        return np.where(gap<=TOL,np.minimum(0.,gap),np.sqrt(np.minimum(dist_wall,dist_corner))).min(axis=1)


def official_boundaries():
    dest,B,d=frame()
    p=np.column_stack((d["x"],d["y"]))
    n=np.column_stack((-np.sin(d["phi"]),np.cos(d["phi"])))
    return np.stack([p+d[b][:,None]*n for b in ("border_min","border_max")])


def sweep(times,poses):
    t=np.arange(round(times[-1]*1000)+1)/1000
    q=np.column_stack([np.interp(t,times,z) for z in (*poses[:,:2].T,np.unwrap(poses[:,2]))])
    motion=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)+RADIUS*np.abs(np.diff(q[:,2]))
    return t,q,motion


def evaluate_gap(t,q,motion,gap):
    contact=gap<=TOL
    first=int(np.argmax(contact))
    loc=int(np.argmin(gap))
    return dict(min_clearance_m=float(gap[loc]),
                continuous_interp_lower_bound_m=float(np.min(np.minimum(gap[1:],gap[:-1])-motion/2)),
                contact_samples_1ms=int(contact.sum()),contact_samples_10ms=int(contact[::10].sum()),
                first_contact_s=float(t[first]) if contact.any() else None,
                first_contact_pose=q[first].tolist() if contact.any() else None,
                closest_s=float(t[loc]),closest_pose=q[loc].tolist())


def boundary_gap(q,reverse):
    lines=official_boundaries()
    clear=np.empty(len(q))
    for phase in (False,True):
        indexes=np.flatnonzero(np.asarray(reverse)==phase)
        original=lines[:,299:] if phase else lines[:,:300]
        segments=np.concatenate([np.stack([m[:-1],m[1:]],axis=1) for m in original])
        segment_min=segments.min(axis=1)
        segment_max=segments.max(axis=1)
        for part in np.array_split(indexes,max(1,len(indexes)//180)):
            if not part.size:
                continue
            lo,hi=q[part,:2].min(axis=0),q[part,:2].max(axis=0)
            eligible=np.all((segment_max>=lo-RADIUS-1.0)&(segment_min<=hi+RADIUS+1.0),axis=1)
            if eligible.any():
                nearby=SideLines(segments[eligible])
                clear[part]=np.minimum(1.0,nearby.distance(q[part]))
            else:
                clear[part]=1.
    return clear


def audit(t,positions,reverse,polygon,existing_boundary=None):
    tt,qq,motion=sweep(t,positions)
    reverse=np.asarray(reverse)
    phase=reverse[np.minimum(np.searchsorted(t,tt,side="right")-1,len(reverse)-1)]
    obs=Obstacles([polygon])
    obstacle=np.concatenate([obs.distance(piece) for piece in np.array_split(qq,max(1,len(qq)//2500))])
    aisle=existing_boundary
    if aisle is None:
        aisle=evaluate_gap(tt,qq,motion,boundary_gap(qq,phase))
    return dict(obstacle=evaluate_gap(tt,qq,motion,obstacle),original_boundary=aisle)
