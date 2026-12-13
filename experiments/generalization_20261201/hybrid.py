"""Bounded local Hybrid A* for the track-6 docking experiments."""
import ctypes
import heapq
import math
import time

import numpy as np
from numba import njit


clock_gettime = ctypes.CDLL(None).clock_gettime
clock_gettime.argtypes = (ctypes.c_int, ctypes.c_void_p)
clock_gettime.restype = ctypes.c_int


@njit(cache=True)
def monotonic_ns(stamp):
    clock_gettime(1, stamp.ctypes)
    return stamp[0] * 1_000_000_000 + stamp[1]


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


@njit(cache=True)
def dubins(x, y, yaw, tx, ty, tyaw, gear, kmax):
    """Return the four analytic CSC Dubins connections, shortest first outside."""
    direction_offset = math.pi if gear < 0 else 0.
    dx, dy = tx-x, ty-y
    distance = math.hypot(dx,dy)*kmax
    heading = math.atan2(dy,dx)
    a, b = yaw+direction_offset-heading, tyaw+direction_offset-heading
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a-b)
    result = np.zeros((4,3))
    result[:, 1] = np.inf
    turn = np.array([[1.,1.],[-1.,-1.],[1.,-1.],[-1.,1.]])
    for i in range(4):
        if i == 0:
            p2 = 2+distance**2-2*cab+2*distance*(sa-sb)
            direction = math.atan2(cb-ca,distance+sa-sb)
        elif i == 1:
            p2 = 2+distance**2-2*cab+2*distance*(sb-sa)
            direction = math.atan2(ca-cb,distance-sa+sb)
        elif i == 2:
            p2 = -2+distance**2+2*cab+2*distance*(sa+sb)
            direction = math.atan2(-ca-cb,distance+sa+sb)-math.atan2(-2.,math.sqrt(max(0.,p2)))
        else:
            p2 = -2+distance**2+2*cab-2*distance*(sa+sb)
            direction = math.atan2(ca+cb,distance-sa-sb)-math.atan2(2.,math.sqrt(max(0.,p2)))
        if p2 >= 0:
            result[i,0] = (turn[i,0]*(direction-a)) % (2*math.pi)
            result[i,1] = math.sqrt(p2)
            result[i,2] = (turn[i,1]*(b-direction)) % (2*math.pi)
    return result/kmax, turn


@njit(cache=True)
def analytic_tail(point, target, gear, box, geom, walls, cells, cell_data, margin):
    kmax = math.tan(geom[4])/geom[3]
    lengths, signs = dubins(point[0],point[1],point[2],target[0],target[1],target[2],gear,kmax)
    best = 7.0
    best_choice = -1
    for m in range(4):
        total = np.sum(lengths[m])
        if total > best:
            continue
        x,y,yaw = point[:3]
        passed = True
        for j in range(3):
            count = max(1,int(math.ceil(lengths[m,j]/.12)))
            d = gear*lengths[m,j]/count
            curvature = 0. if j==1 else gear*kmax*signs[m,j//2]
            for k in range(count):
                x,y,yaw = advance(x,y,yaw,curvature,d)
                if not safe_pose(x,y,yaw,box,geom,walls,cells,cell_data,margin):
                    passed = False
                    break
            if not passed:
                break
        if passed and math.hypot(x-target[0],y-target[1])<1e-5 and abs(angle(yaw-target[2]))<1e-5:
            best = total
            best_choice = m
    return best_choice, lengths, signs


@njit(nogil=True)
def search(start, target, box, geom, walls, cells, cell_data, gear, allow_switch, budget_ns, margin):
    stamps = np.empty(2,np.int64)
    deadline = monotonic_ns(stamps)+budget_ns
    local_x=max(8.,abs(target[0]-start[0])+2.)
    local_y=max(8.,abs(target[1]-start[1])+2.)
    capacity = 45000
    records = np.empty((capacity,7))
    records[0] = np.array([start[0],start[1],start[2],float(gear),0.,-1.,0.])
    count = 1
    expanded = 0
    queue = [(0.,0)]
    seen = {(0,0,0,0):1e12}
    kmax = math.tan(geom[4])/geom[3]
    while queue and count+10<capacity:
        if expanded%8==0 and monotonic_ns(stamps)>=deadline:
            break
        _,idx = heapq.heappop(queue)
        x,y,yaw,g,previous,parent,distance = records[idx]
        expanded += 1
        d = math.hypot(x-target[0],y-target[1])
        if d < 2.8 and abs(angle(target[2]-yaw)) < .8:
            hit, lengths, signs = analytic_tail(records[idx],target,int(g),box,geom,walls,cells,cell_data,margin)
            if hit>=0:
                return records[:count],idx,lengths[hit],signs[hit],expanded
        for gear_idx in range(2 if allow_switch else 1):
            direction = g if gear_idx==0 else -g
            for steer_index in range(5):
                curvature = math.tan(.5*(steer_index-2)*geom[4])/geom[3]
                nx,ny,nyaw = x,y,yaw
                clear = True
                for _ in range(4):
                    nx,ny,nyaw=advance(nx,ny,nyaw,curvature,direction*.125)
                    if not safe_pose(nx,ny,nyaw,box,geom,walls,cells,cell_data,margin):
                        clear=False
                        break
                if not clear or abs(nx-start[0])>local_x or abs(ny-start[1])>local_y:
                    continue
                key=(int(round((nx-start[0])/.27)),int(round((ny-start[1])/.27)),
                     int(round(angle(nyaw)/(.2))),int(direction))
                nd=distance+.5+.09*abs(curvature-previous)/kmax+(.13 if direction>0 and gear<0 else 0.)
                if direction!=g:
                    nd+=3.0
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
                ndist=math.hypot(nx-target[0],ny-target[1])
                nh=abs(angle(target[2]-nyaw))/kmax
                heapq.heappush(queue,(nd+1.9*max(ndist,nh),count))
                count+=1
    return records[:0],-1,np.zeros(3),np.zeros(2),expanded


class HybridAStar:
    def __init__(self, vertices, boundaries, geometry, max_margin=.12):
        vertices = np.asarray(vertices)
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

    def solve(self, start, goal, budget_ms=38., terminal_gear=None, allow_switch=False, gear=-1, margin=.02):
        target = goal[:3].copy()
        final_leg = 0.
        if terminal_gear is not None:
            final_leg = terminal_gear*(max(self.geom[:2]) + .4*self.geom[3])
            for d in np.linspace(-final_leg,0.,1+math.ceil(abs(final_leg)/.10)):
                if not self.clear(advance(*goal[:3],0.,d),margin):
                    return None,0
            target[:2] -= final_leg*np.array([np.cos(goal[2]),np.sin(goal[2])])
        states, index, tail, signs, expanded = search(start,target,self.box,self.geom,self.walls,self.cells,
                                                      self.cell_data,gear,allow_switch,int(budget_ms*1e6),margin)
        if index<0:
            return None, expanded
        route = []
        while index>=0:
            route.append(states[index].copy())
            index = int(states[index,5])
        route = route[::-1]
        segments = [(row[3]*.5,row[4]) for row in route[1:]]
        gear = route[-1][3]
        kmax = np.tan(self.geom[4])/self.geom[3]
        segments.extend((gear*d,0. if j==1 else gear*kmax*signs[j//2]) for j,d in enumerate(tail) if d>1e-8)
        if final_leg:
            segments.append((final_leg,0.))
        samples = [[*start[:3],float(np.sign(segments[0][0])) if segments else float(gear),0.,0.]]
        for d,k in segments:
            n=max(1,math.ceil(abs(d)/.06))
            for _ in range(n):
                now=samples[-1]
                q=advance(now[0],now[1],now[2],k,d/n)
                samples.append([*q,np.sign(d),np.arctan(self.geom[3]*k),now[5]+abs(d)/n])
        return np.asarray(samples),expanded
