"""Node-budgeted local Hybrid A* with grid distances and Reeds–Shepp tails."""
import heapq
import math
import time

import numpy as np
from numba import njit

from obca_reeds_shepp import family


@njit(cache=True)
def angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def advance(x, y, yaw, curvature, length):
    end = yaw + curvature * length
    if abs(curvature) < 1e-10:
        return x+length*math.cos(yaw), y+length*math.sin(yaw), end
    return (x+(math.sin(end)-math.sin(yaw))/curvature,
            y+(math.cos(yaw)-math.cos(end))/curvature, end)


@njit(cache=True)
def safe_pose(x, y, yaw, boxes, geometry, wall_points, cells, cell_data, margin):
    front, rear, half, _, _ = geometry
    c, s = math.cos(yaw), math.sin(yaw)
    center_offset = (front-rear)/2
    length_half = (front+rear)/2
    cx, cy = x+c*center_offset, y+s*center_offset
    # Disjoint enclosing circles exempt a box from the rectangle SAT.
    for box in boxes:
        if (cx-box[0])**2+(cy-box[1])**2 <= (math.hypot(length_half, half)+math.hypot(box[4], box[5])+margin)**2:
            dx, dy = box[0]-cx, box[1]-cy
            cb, sb = box[2], box[3]
            dot, cross = c*cb+s*sb, c*sb-s*cb
            if (abs(dx*c+dy*s) < length_half+box[4]*abs(dot)+box[5]*abs(cross)+margin
                    and abs(-dx*s+dy*c) < half+box[4]*abs(cross)+box[5]*abs(dot)+margin
                    and abs(dx*cb+dy*sb) < box[4]+length_half*abs(dot)+half*abs(cross)+margin
                    and abs(-dx*sb+dy*cb) < box[5]+length_half*abs(cross)+half*abs(dot)+margin):
                return False
    i = int(math.floor((cx-cell_data[0])/cell_data[2]))
    j = int(math.floor((cy-cell_data[1])/cell_data[2]))
    if i < 0 or j < 0 or i >= cells.shape[0] or j >= cells.shape[1]:
        return False
    for idx in cells[i,j]:
        if idx < 0:
            break
        ax,ay,bx,by,nx,ny = wall_points[idx]
        ux,uy,vx,vy = ax-cx,ay-cy,bx-cx,by-cy
        h1,h2 = ux*c+uy*s,vx*c+vy*s
        if min(h1,h2) > length_half+margin or max(h1,h2) < -length_half-margin:
            continue
        l1,l2 = -ux*s+uy*c,-vx*s+vy*c
        if min(l1,l2) > half+margin or max(l1,l2) < -half-margin:
            continue
        half_proj = length_half*abs(c*nx+s*ny)+half*abs(-s*nx+c*ny)
        if abs(ux*nx+uy*ny) < half_proj+margin:
            return False
    return True


GRID_STEP=.25


@njit(cache=True)
def dijkstra(occupied, goal_x, goal_y):
    """Exact shortest distances on the local eight-connected point lattice."""
    nx,ny=occupied.shape
    size=nx*ny
    distance=np.full((nx,ny),-1,dtype=np.int32)
    if not(0<=goal_x<nx and 0<=goal_y<ny):
        return distance
    # Dial buckets are faster than a Python/Numba heap for two small edge costs.
    last=14*size
    heads=np.full(last+1,-1,dtype=np.int32)
    nodes=np.empty(8*size+1,dtype=np.int32)
    links=np.empty_like(nodes)
    heads[0]=0
    nodes[0]=goal_x*ny+goal_y
    links[0]=-1
    added=1
    queued=1
    current=0
    distance[goal_x,goal_y]=0
    for current in range(last+1):
        if queued==0:
            break
        item=heads[current]
        while item>=0:
            queued-=1
            x,y=nodes[item]//ny,nodes[item]%ny
            item=links[item]
            if distance[x,y]!=current:
                continue
            for dx in range(-1,2):
                for dy in range(-1,2):
                    i,j=x+dx,y+dy
                    if not(0<=i<nx and 0<=j<ny) or (dx==0 and dy==0) or occupied[i,j]:
                        continue
                    if dx!=0 and dy!=0 and (occupied[x,j] or occupied[i,y]):
                        continue
                    new=current+(14 if dx!=0 and dy!=0 else 10)
                    if distance[i,j]>=0 and distance[i,j]<=new:
                        continue
                    distance[i,j]=new
                    nodes[added]=i*ny+j
                    links[added]=heads[new]
                    heads[new]=added
                    added+=1
                    queued+=1
    return distance


@njit(cache=True)
def spatial_bound(x,y,origin,distances):
    i,j=int(round((x-origin[0])/GRID_STEP)),int(round((y-origin[1])/GRID_STEP))
    return 0<=i<distances.shape[0] and 0<=j<distances.shape[1]


@njit(cache=True)
def point_heuristic(x,y,target,origin,distances):
    exact=math.hypot(x-target[0],y-target[1])
    i,j=int(round((x-origin[0])/GRID_STEP)),int(round((y-origin[1])/GRID_STEP))
    if 0<=i<distances.shape[0] and 0<=j<distances.shape[1] and distances[i,j]>=0:
        return max(exact,(GRID_STEP/10)*distances[i,j])
    return exact


@njit(cache=True)
def analytic_tail(pose, target, gear, switches_allowed, may_reverse_now, end_gear,
                  boxes, geom, walls, cells, cell_data, margin, origin, distances):
    kmax=math.tan(geom[4])/geom[3]
    c,s=math.cos(pose[2]),math.sin(pose[2])
    dx,dy=target[0]-pose[0],target[1]-pose[1]
    u,v=(c*dx+s*dy)*kmax,(-s*dx+c*dy)*kmax
    heading=angle(target[2]-pose[2])
    best=9.
    best_lengths=np.zeros(5)
    best_curvature=np.zeros(5)
    found=False
    if math.hypot(dx,dy)<1e-7 and abs(heading)<1e-7 and (end_gear==0 or end_gear==gear):
        return True,best_lengths,best_curvature
    for family_id in range(12):
        for transform in range(4):
            time_sign=-1 if transform&1 else 1
            reflection_sign=-1 if transform&2 else 1
            lengths,signs=family(family_id,time_sign*u,reflection_sign*v,time_sign*reflection_sign*heading)
            if not lengths.size or not np.all(np.isfinite(lengths)):
                continue
            total=0.
            active_gear=gear
            switches=0
            first=True
            passed=True
            for k in range(lengths.size):
                length=lengths[k]*time_sign/kmax
                if abs(length)<1e-8:
                    continue
                direction=1 if length>0 else -1
                if direction!=active_gear:
                    if first and not may_reverse_now:
                        passed=False
                        break
                    switches+=1
                    active_gear=direction
                first=False
                total+=abs(length)
            cost=total+2.8*switches
            if (not passed or first or switches>switches_allowed or cost>=best
                    or (end_gear!=0 and active_gear!=end_gear)):
                continue
            x,y,yaw=pose[:3]
            for k in range(lengths.size):
                length=lengths[k]*time_sign/kmax
                if abs(length)<1e-8:
                    continue
                n=max(1,int(math.ceil(abs(length)/.10)))
                curvature=kmax*signs[k]*reflection_sign
                for _ in range(n):
                    x,y,yaw=advance(x,y,yaw,curvature,length/n)
                    if (not spatial_bound(x,y,origin,distances)
                            or not safe_pose(x,y,yaw,boxes,geom,walls,cells,cell_data,margin)):
                        passed=False
                        break
                if not passed:
                    break
            if passed and math.hypot(x-target[0],y-target[1])<1e-5 and abs(angle(yaw-target[2]))<1e-5:
                best=cost
                found=True
                best_lengths[:]=0.
                best_curvature[:]=0.
                for k in range(lengths.size):
                    best_lengths[k]=lengths[k]*time_sign/kmax
                    best_curvature[k]=signs[k]*reflection_sign*kmax
    return found,best_lengths,best_curvature


@njit(cache=True,nogil=True)
def search(start,target,boxes,geom,walls,cells,cell_data,origin,distances,gear,
           allow_switch,end_gear,max_expansions,margin,nearby):
    capacity=1+10*max_expansions
    records=np.empty((capacity,7))
    records[0]=np.array([start[0],start[1],start[2],float(gear),0.,-1.,0.])
    count=1
    expanded=0
    queue=[(0.,0)]
    seen={(0,0,int(round(angle(start[2])/.2)),gear):0.}
    kmax=math.tan(geom[4])/geom[3]
    can_start_reverse=abs(start[3])<.05
    while queue and expanded<max_expansions:
        _,idx=heapq.heappop(queue)
        x,y,yaw,g,previous,parent,distance=records[idx]
        gx=int(round((x-start[0])/.27))
        gy=int(round((y-start[1])/.27))
        gh=int(round(angle(yaw)/.2))
        if distance>seen.get((gx,gy,gh,int(g)),1e12):
            continue
        expanded+=1
        available_switch=int(allow_switch and g==gear)
        may_switch=bool(available_switch and (idx!=0 or can_start_reverse))
        d=math.hypot(x-target[0],y-target[1])
        if d<nearby and abs(angle(target[2]-yaw))<1.35:
            hit,lengths,curvatures=analytic_tail(
                records[idx],target,int(g),available_switch,idx!=0 or can_start_reverse,end_gear,
                boxes,geom,walls,cells,cell_data,margin,origin,distances)
            if hit:
                return records[:count],idx,lengths,curvatures,expanded
        for gear_idx in range(2 if may_switch else 1):
            direction=g if gear_idx==0 else -g
            for steer_index in range(5):
                curvature=math.tan(.5*(steer_index-2)*geom[4])/geom[3]
                nx,ny,nyaw=x,y,yaw
                clear=True
                for _ in range(4):
                    nx,ny,nyaw=advance(nx,ny,nyaw,curvature,direction*.125)
                    if (not spatial_bound(nx,ny,origin,distances)
                            or not safe_pose(nx,ny,nyaw,boxes,geom,walls,cells,cell_data,margin)):
                        clear=False
                        break
                if not clear:
                    continue
                key=(int(round((nx-start[0])/.27)),int(round((ny-start[1])/.27)),
                     int(round(angle(nyaw)/.2)),int(direction))
                nd=distance+.5+.09*abs(curvature-previous)/kmax
                if direction!=g:
                    nd+=2.8
                if nd>=seen.get(key,1e12):
                    continue
                seen[key]=nd
                records[count,0]=nx
                records[count,1]=ny
                records[count,2]=nyaw
                records[count,3]=direction
                records[count,4]=curvature
                records[count,5]=idx
                records[count,6]=nd
                ndist=point_heuristic(nx,ny,target,origin,distances)
                nh=abs(angle(target[2]-nyaw))/kmax
                heapq.heappush(queue,(nd+1.9*max(ndist,nh),count))
                count+=1
    return records[:0],-1,np.zeros(5),np.zeros(5),expanded


@njit(cache=True)
def place_walls(occupied,origin,walls):
    rad=.15
    nx,ny=occupied.shape
    for ax,ay,bx,by,_,_ in walls:
        imin=max(0,int(math.ceil((min(ax,bx)-rad-origin[0])/GRID_STEP)))
        imax=min(nx-1,int(math.floor((max(ax,bx)+rad-origin[0])/GRID_STEP)))
        jmin=max(0,int(math.ceil((min(ay,by)-rad-origin[1])/GRID_STEP)))
        jmax=min(ny-1,int(math.floor((max(ay,by)+rad-origin[1])/GRID_STEP)))
        dx,dy=bx-ax,by-ay
        length2=dx*dx+dy*dy
        for i in range(imin,imax+1):
            for j in range(jmin,jmax+1):
                qx,qy=origin[0]+GRID_STEP*i-ax,origin[1]+GRID_STEP*j-ay
                frac=min(1.,max(0.,(qx*dx+qy*dy)/length2))
                if (qx-frac*dx)**2+(qy-frac*dy)**2<=rad**2:
                    occupied[i,j]=True


class HybridAStar:
    def __init__(self, vertices, boundaries, geometry, max_margin=.12):
        vertices = np.asarray(vertices)
        self.vertices=vertices
        a,b = vertices[:,1]-vertices[:,0], vertices[:,3]-vertices[:,0]
        la,lb = np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
        self.box = np.c_[vertices.mean(axis=1),a/la[:,None],la/2,lb/2]
        self.geom = np.asarray(geometry, dtype=float)
        sides = boundaries
        pairs = np.concatenate([np.stack((line[:-1],line[1:]),axis=1) for line in sides])
        edges = pairs[:,1]-pairs[:,0]
        length = np.linalg.norm(edges,axis=1)
        pairs, edges, length = pairs[length>1e-9], edges[length>1e-9], length[length>1e-9]
        self.walls = np.c_[pairs.reshape(-1,4),np.c_[edges[:,1],-edges[:,0]]/length[:,None]]
        low = np.minimum(sides.min(axis=(0,1)),vertices.min(axis=(0,1)))-16
        high = np.maximum(sides.max(axis=(0,1)),vertices.max(axis=(0,1)))+16
        spacing = .7
        self.cell_data = np.r_[low,spacing]
        nx,ny = np.ceil((high-low)/spacing).astype(int)
        midpoint = (pairs[:,0]+pairs[:,1])/2
        radius = math.hypot((geometry[0]+geometry[1])/2, geometry[2])+max_margin
        padding = radius + spacing*math.sqrt(.5) + length/2
        nearby = []
        for i in range(nx):
            for j in range(ny):
                center = low + spacing*(np.array([i,j])+.5)
                nearby.append(np.flatnonzero(np.sum((midpoint-center)**2,axis=1)<=padding**2))
        self.cells = np.full((nx,ny,max(map(len,nearby))+1),-1,dtype=np.int32)
        for cell, ids in zip(self.cells.reshape(nx*ny,-1),nearby):
            cell[:len(ids)]=ids

    def clear(self, pose, margin):
        return safe_pose(pose[0],pose[1],pose[2],self.box,self.geom,self.walls,self.cells,self.cell_data,margin)

    def search_grid(self,start,goal):
        points=np.vstack((start[:2],goal[:2],self.vertices.reshape(-1,2)))
        origin=np.floor((points.min(axis=0)-6.)/GRID_STEP)*GRID_STEP
        upper=np.ceil((points.max(axis=0)+6.)/GRID_STEP)*GRID_STEP
        nx,ny=(np.rint((upper-origin)/GRID_STEP).astype(int)+1)
        occupied=np.zeros((nx,ny),dtype=np.bool_)
        gx,gy=np.meshgrid(origin[0]+GRID_STEP*np.arange(nx),origin[1]+GRID_STEP*np.arange(ny),indexing='ij')
        for box in self.box:
            dx,dy=gx-box[0],gy-box[1]
            occupied|=(abs(dx*box[2]+dy*box[3])<=box[4]+.09)&(abs(-dx*box[3]+dy*box[2])<=box[5]+.09)
        place_walls(occupied,origin,self.walls)
        target=np.rint((goal[:2]-origin)/GRID_STEP).astype(int)
        return origin,occupied,target

    def solve(self, start, goal, max_expansions, terminal_gear=None, allow_switch=False,
              gear=-1, margin=.02, aligned=False, end_gear=0, aligned_length=1.8):
        target=goal[:3].copy()
        final_leg=0.
        if not self.clear(start[:3],margin) or not self.clear(goal[:3],margin):
            return None,0,0.,'endpoint_inside_margin'
        if aligned:
            final_leg=terminal_gear*aligned_length
            for d in np.linspace(-final_leg,0.,1+math.ceil(abs(final_leg)/.10)):
                if not self.clear(advance(*goal[:3],0.,d),margin):
                    return None,0,0.,'aligned_entry_blocked'
            target[:2]-=final_leg*np.array([np.cos(goal[2]),np.sin(goal[2])])
            end_gear=terminal_gear if allow_switch else gear

        start_grid=time.perf_counter_ns()
        origin,occupancy,destination=self.search_grid(start,target)
        grid=dijkstra(occupancy,destination[0],destination[1])
        grid_ms=(time.perf_counter_ns()-start_grid)*1e-6
        states,index,tail,curvatures,expanded=search(
            start,target,self.box,self.geom,self.walls,self.cells,self.cell_data,origin,grid,
            gear,allow_switch,end_gear,max_expansions,margin,3.5)
        if index<0:
            return None,expanded,grid_ms,'node_limit' if expanded>=max_expansions else 'exhausted'
        route=[]
        while index>=0:
            route.append(states[index].copy())
            index=int(states[index,5])
        segments=[(row[3]*.5,row[4]) for row in route[-2::-1]] if len(route)>1 else []
        segments.extend((length,curvature) for length,curvature in zip(tail,curvatures) if abs(length)>1e-8)
        if final_leg:
            segments.append((final_leg,0.))
        if not segments:
            return None,expanded,grid_ms,'zero_motion'
        samples=[[ *start[:3],float(np.sign(segments[0][0])),0.,0.]]
        for length,curvature in segments:
            count=max(1,math.ceil(abs(length)/.06))
            for _ in range(count):
                now=samples[-1]
                pose=advance(now[0],now[1],now[2],curvature,length/count)
                samples.append([*pose,np.sign(length),np.arctan(self.geom[3]*curvature),now[5]+abs(length)/count])
        return np.asarray(samples),expanded,grid_ms,'route'
