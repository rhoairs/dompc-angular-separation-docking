"""acados extension with two optimized separating directions and physical I/O."""
import inspect
from pathlib import Path

from casadi import Function, MX, cos, sin, vertcat
import numpy as np

from obca_geometry import bench, support_axes
from local_walls import SLOTS as WALL_SLOTS


SLOTS=2
WIDTH=15  # I, center[2], four relative vertices[8], margin, alpha_ref, eta_ref, terminal alpha
L1=1e5
L2=2e5
PHYSICAL=.04
BUFFER=.03
MARGIN=PHYSICAL+BUFFER


def model_factory(original):
    def build():
        model, constraint, extra=original()
        size=model.p.size1()
        obstacle_parameters=MX.sym('obca_slots',SLOTS*WIDTH)
        model.wall_parameters=MX.sym('local_walls',3*WALL_SLOTS)
        model.p_list=[*model.p_list,obstacle_parameters,model.wall_parameters]
        model.obca_parameters=obstacle_parameters
        model.p=vertcat(*model.p_list)
        model.params.N_parameters=model.p.size1()
        for name,fn in vars(extra).items():
            args=[MX.sym(f'arg_{i}',*fn.size_in(i)) for i in range(fn.n_in()-1)]
            setattr(extra,name,Function(name,[*args,model.p],[fn(*args,model.p[:size])]))
        # The stock planner still uses only physical inputs. These four
        # additional symbols are installed on the compiled OCP below.
        model.obca_controls=MX.sym('separating_parameters',2*SLOTS)
        return model,constraint,extra
    return build


class PhysicalInterface:
    """Present the author's three-input interface while acados solves all seven."""
    def __init__(self, raw):
        self.raw=raw

    def __getattr__(self, name):
        return getattr(self.raw,name)

    def get(self, stage, field):
        value=self.raw.get(stage,field)
        return value[:3] if field=='u' else value

    def set(self, stage, field, value):
        if field=='u':
            value=np.r_[value,np.zeros(2*SLOTS)]
        self.raw.set(stage,field,value)


def configure_ocp(ocp, model, infinity):
    native=ocp.model
    native.u=vertcat(model.u,model.obca_controls)
    state=model.x
    x,y,psi=state[0],state[1],state[2]
    c,s=cos(psi),sin(psi)
    hard=[]
    soft=[]
    terminal=[]
    proximal=0
    for m in range(SLOTS):
        p=model.obca_parameters[m*WIDTH:(m+1)*WIDTH]
        active,center_x,center_y,d=p[0],p[1],p[2],p[11]
        alpha,eta=model.obca_controls[m*2],model.obca_controls[m*2+1]
        a,b=cos(alpha),sin(alpha)
        proximal+=.01*(alpha-p[12])**2+.001*(eta-p[13])**2
        hard.extend(eta-a*p[i]-b*p[i+1] for i in (3,5,7,9))
        a_terminal,b_terminal=cos(p[14]),sin(p[14])
        for cx,cy in bench.CORNERS:
            dx=x+c*cx-s*cy-center_x
            dy=y+s*cx+c*cy-center_y
            soft.append(active*(a*dx+b*dy-eta-d))
            # At N, p[13] stores the exact goal-axis obstacle support.
            terminal.append(active*(a_terminal*dx+b_terminal*dy-p[13]-d))

    for j in range(WALL_SLOTS):
        a,b,c0=model.wall_parameters[3*j:3*j+3].nz
        for cx,cy in bench.CORNERS:
            gap=a*(x+c*cx-s*cy)+b*(y+s*cx+c*cy)+c0
            soft.append(gap)
            terminal.append(gap)

    native.con_h_expr=vertcat(native.con_h_expr,*hard,*soft)
    native.con_h_expr_e=vertcat(native.con_h_expr_e,*terminal)
    native.cost_expr_ext_cost+=proximal
    native.cost_expr_ext_cost_0+=proximal
    for suffix,new_count in (('',len(hard)+len(soft)),('_e',len(terminal))):
        constraints=ocp.constraints
        lower=np.r_[getattr(constraints,'lh'+suffix),np.zeros(new_count)]
        upper=np.r_[getattr(constraints,'uh'+suffix),np.full(new_count,infinity)]
        setattr(constraints,'lh'+suffix,lower)
        setattr(constraints,'uh'+suffix,upper)
        setattr(constraints,'idxsh'+suffix,np.arange(len(lower)-len(soft),len(lower)))
        for key,weight in (('zl',L1),('zu',L1),('Zl',L2),('Zu',L2)):
            setattr(ocp.cost,key+suffix,np.full(len(soft),weight))
    # Preserve the exact objective Hessian and its positive auxiliary diagonal.
    # Use first-order constraint linearization rather than the nonconvex
    # multiplier-weighted curvature of trigonometric collision constraints.
    ocp.solver_options.exact_hess_constr=0


def solver_factory(original):
    source=inspect.getsource(original)
    anchor='    json_filename: str = "acados_" + suffix + ".json"'
    assert source.count(anchor)==1
    source=source.replace(anchor,'    extend_ocp(ocp, model, ACADOS_INFTY)\n'+anchor)
    anchor='        ocp_solver = AcadosOcpSolver(ocp, json_file=json_filename)'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        exists = Path(json_filename).exists() and Path(ocp.code_export_directory, 'libacados_ocp_solver_ocp_bicycle.so').exists()
        ocp_solver = PhysicalInterface(AcadosOcpSolver(ocp, json_file=json_filename, generate=not exists, build=not exists))''')
    scope=dict(original.__globals__,USE_CYTHON=False,extend_ocp=configure_ocp,
               PhysicalInterface=PhysicalInterface,Path=Path)
    exec(compile(source,'<official factory with compact OBCA extension>','exec'),scope)
    return scope[original.__name__]


class Separators:
    def __init__(self, boxes, goal, horizon, wheelbase):
        self.boxes=np.asarray(boxes)
        self.count=len(boxes)
        if not 1<=self.count<=SLOTS:
            raise ValueError('Expected one or two rectangle obstacles')
        self.goal=np.asarray(goal)
        self.goal_axis_range=3.
        self.horizon=horizon
        self.parameters=np.zeros((horizon+1,SLOTS,WIDTH))
        self.centers=self.boxes.mean(axis=1)
        self.relative=self.boxes-self.centers[:,None,:]
        _,goal_gaps=support_axes(self.goal[None],self.boxes)
        if np.any(goal_gaps<=0):
            raise ValueError('A frozen goal footprint intersects an obstacle')
        self.goal_gaps=goal_gaps[0]
        self.margins=np.minimum(MARGIN,.5*self.goal_gaps)
        self.goal_axis=self.seed(self.goal[None])[0]
        self.previous=None
        self.last_terminal=None
        self.mode_history=[]

        p=self.parameters
        p[:, :self.count, 1:3]=self.centers
        p[:, :self.count, 3:11]=self.relative.reshape(self.count,8)
        p[:, :self.count, 11]=self.margins
        p[-1, :self.count, 14]=self.goal_axis[:,0]
        p[-1, :self.count, 13]=self.goal_axis[:,1]

    def seed(self, poses):
        old,_=support_axes(poses,self.boxes)
        normal=-old[...,:2]  # towards the vehicle
        angle=np.unwrap(np.arctan2(normal[...,1],normal[...,0]),axis=0)
        offset=np.einsum('nmi,mvi->nmv',normal,self.relative).max(axis=-1)
        return np.stack((angle,offset),axis=-1)

    def prepare(self, poses, final_segment, new_route, tick):
        p=self.parameters
        p[1:-1,:self.count,0]=1.
        previous_end=poses[-1,:3] if self.last_terminal is None else self.last_terminal
        goal_mode=bool(final_segment and np.linalg.norm(previous_end[:2]-self.goal[:2])<self.goal_axis_range)
        terminal=self.goal_axis if goal_mode else self.seed(previous_end[None])[0]
        p[-1,:self.count,0]=1.
        p[-1,:self.count,14]=terminal[:,0]
        p[-1,:self.count,13]=terminal[:,1]
        if not self.mode_history or self.mode_history[-1]['goal_axis']!=goal_mode:
            self.mode_history.append(dict(tick=tick,goal_axis=goal_mode))
        aux=np.zeros((self.horizon,SLOTS,2))
        if self.previous is None or new_route:
            aux[:,:self.count]=self.seed(poses[:-1])
            if self.previous is not None:
                wrap=np.rint((self.previous[1,:self.count,0]-aux[0,:self.count,0])/(2*np.pi))
                aux[:,:self.count,0]+=2*np.pi*wrap
        else:
            aux[:-1]=self.previous[1:]
            aux[-1]=self.previous[-1]
        p[:-1,:,12:14]=aux
        return aux,p.reshape(self.horizon+1,-1)

    def store(self, ext_inputs, terminal_pose):
        self.last_terminal=terminal_pose[:3].copy()
        self.previous=ext_inputs[:,3:].reshape(self.horizon,SLOTS,2).copy()
        return self.previous

    def hard_residual(self, aux):
        normals=np.stack((np.cos(aux[1:,:self.count,0]),np.sin(aux[1:,:self.count,0])),axis=-1)
        gap=np.einsum('nmi,mji->nmj',normals,self.relative)-aux[1:,:self.count,1,None]
        return float(max(0.,gap.max()))
