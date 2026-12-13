"""Standard signed-distance OBCA path stages for the isolated ablation."""
import types

from casadi import DM, Function, MX, cos, dot, sin, substitute, vertcat
import numpy as np

import compact_model as frozen
from local_walls import SLOTS as WALL_SLOTS

SLOTS=frozen.SLOTS
DUALS=8
STATIC_WIDTH=12  # 4 by 2 outward normals, 4 relative supports
PARAM_WIDTH=15  # static geometry plus reference n_x, n_y, eta
G=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
BODY_LIMITS=np.array([frozen.bench.FRONT,frozen.bench.REAR,frozen.bench.HALF,frozen.bench.HALF])
COLLAPSE_TOL=1e-3


def model_factory(original):
    base=frozen.model_factory(original)

    def build():
        model,constraint,extra=base()
        size=model.p.size1()
        model.dual_parameters=MX.sym('dual_geometry',SLOTS*PARAM_WIDTH)
        model.dual_controls=MX.sym('separation_dual',SLOTS*DUALS)
        model.p_list=[*model.p_list,model.dual_parameters]
        model.p=vertcat(*model.p_list)
        model.params.N_parameters=model.p.size1()
        for name,fn in vars(extra).items():
            args=[MX.sym(f'arg_{i}',*fn.size_in(i)) for i in range(fn.n_in()-1)]
            setattr(extra,name,Function(name,[*args,model.p],[fn(*args,model.p[:size])]))
        return model,constraint,extra

    return build


class PhysicalInterface(frozen.PhysicalInterface):
    def set(self,stage,field,value):
        if field=='u':
            value=np.r_[value,np.zeros(SLOTS*DUALS)]
        self.raw.set(stage,field,value)


def configure_ocp(ocp, model, infinity):
    """Replace only the intermediate obstacle formulation.

    This is Zhang–Liniger–Borrelli Theorem 2, with the distance/slack
    threshold shifted by the same positive margin used by the compact arm.
    """
    native=ocp.model
    stock_h=native.con_h_expr
    stock_cost=native.cost_expr_ext_cost
    stock_cost_0=native.cost_expr_ext_cost_0
    stock_lower,stock_upper=ocp.constraints.lh.copy(),ocp.constraints.uh.copy()
    frozen.configure_ocp(ocp,model,infinity)
    walls=substitute(native.con_h_expr[-WALL_SLOTS:],model.obca_controls,MX.zeros(2*SLOTS))
    native.u=vertcat(model.u,model.dual_controls)

    x,y,yaw=model.x[0],model.x[1],model.x[2]
    c,s=cos(yaw),sin(yaw)
    equalities=[]
    distance=[]
    proximal=0
    for m in range(SLOTS):
        p=model.obca_parameters[m*frozen.WIDTH:(m+1)*frozen.WIDTH]
        geom=model.dual_parameters[m*PARAM_WIDTH:(m+1)*PARAM_WIDTH]
        a_x=vertcat(*(geom[2*j] for j in range(4)))
        a_y=vertcat(*(geom[2*j+1] for j in range(4)))
        b=geom[8:12]
        u=model.dual_controls[DUALS*m:DUALS*(m+1)]
        lam,mu=u[:4],u[4:]
        nx,ny=dot(a_x,lam),dot(a_y,lam)
        eta=dot(b,lam)
        active=p[0]
        stationarity=vertcat(mu[0]-mu[1]+c*nx+s*ny,mu[2]-mu[3]-s*nx+c*ny)
        # Keep independent, neutral affine rows for unoccupied slots, where
        # any active collision math and the proximal term are masked out.
        equalities.extend((active*stationarity[0]+(1-active)*(lam[0]-1),
                           active*stationarity[1]+(1-active)*(mu[0]-1),
                           active*(nx**2+ny**2-1)+(1-active)*(lam[2]-1)))
        distance.append(active*((x-p[1])*nx+(y-p[2])*ny-eta-dot(DM(BODY_LIMITS),mu)-p[11]))
        proximal+=active*(frozen.ALPHA_WEIGHT*((nx-geom[12])**2+(ny-geom[13])**2)
                          +frozen.ETA_WEIGHT*(eta-geom[14])**2)
    native.con_h_expr=vertcat(stock_h,*equalities,*distance,walls)
    native.cost_expr_ext_cost=stock_cost+proximal
    native.cost_expr_ext_cost_0=stock_cost_0+proximal
    m_eq=len(equalities)
    m_soft=SLOTS+WALL_SLOTS
    ocp.constraints.lh=np.r_[stock_lower,np.zeros(m_eq+m_soft)]
    ocp.constraints.uh=np.r_[stock_upper,np.zeros(m_eq),np.full(m_soft,infinity)]
    ocp.constraints.idxsh=np.arange(len(stock_lower)+m_eq,len(stock_lower)+m_eq+m_soft)
    for key,weight,wall_weight in (('zl',frozen.L1,frozen.WALL_L1),('zu',frozen.L1,frozen.WALL_L1),
                                   ('Zl',frozen.L2,frozen.WALL_L2),('Zu',frozen.L2,frozen.WALL_L2)):
        setattr(ocp.cost,key,np.r_[np.full(SLOTS,weight),np.full(WALL_SLOTS,wall_weight)])
    ocp.constraints.idxbu=np.arange(3,3+DUALS*SLOTS,dtype=int)
    ocp.constraints.lbu=np.zeros(DUALS*SLOTS)
    ocp.constraints.ubu=np.full(DUALS*SLOTS,infinity)


def solver_factory(original):
    """Use the frozen compile/cache/options wrapper with the dual extension."""
    template=frozen.solver_factory
    scope=dict(template.__globals__,configure_ocp=configure_ocp,PhysicalInterface=PhysicalInterface)
    clone=types.FunctionType(template.__code__,scope)
    return clone(original)


class Separators(frozen.Separators):
    def __init__(self,boxes,goal,horizon,wheelbase):
        super().__init__(boxes,goal,horizon,wheelbase)
        self.A=np.tile(G,(SLOTS,1,1))
        self.b=np.zeros((SLOTS,4))
        for m,quad in enumerate(self.relative):
            axes=quad[[1,3]]-quad[0]
            axes/=np.linalg.norm(axes,axis=1,keepdims=True)
            self.A[m]=np.stack((axes[0],-axes[0],axes[1],-axes[1]))
            self.b[m]=(quad@self.A[m].T).max(axis=0)
        self.dual_p=np.zeros((horizon+1,SLOTS,PARAM_WIDTH))
        self.dual_p[:,:,0:8]=self.A.reshape(SLOTS,8)
        self.dual_p[:,:,8:STATIC_WIDTH]=self.b
        self.duals=None
        self.collapse_nodes=0
        self.collapse_contact_nodes=0
        self.near_zero_all_dual_nodes=0
        self.norm_min=np.inf
        self.norm_error_peak=0.
        self.stationarity_peak=0.
        self.nonnegative_violation_peak=0.

    def prepare(self,poses,final_segment,new_route,tick):
        seed,terminal=frozen.Separators.prepare(self,poses,final_segment,new_route,tick)
        aux=np.ones((self.horizon,SLOTS,DUALS))
        if self.duals is not None and not new_route:
            aux[:-1]=self.duals[1:]
            aux[-1]=self.duals[-1]
        else:
            angle=seed[:,:self.count,0]
            normals=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
            aux[:,:self.count,:4]=np.maximum(0.,np.einsum('mvi,nmi->nmv',self.A[:self.count],normals))
            c,s=np.cos(poses[:-1,2,None]),np.sin(poses[:-1,2,None])
            body=-np.stack((c*normals[...,0]+s*normals[...,1],
                            -s*normals[...,0]+c*normals[...,1]),axis=-1)
            aux[:,:self.count,4:]=np.maximum(0.,body@G.T)
        normal,eta=self.support(aux)
        self.dual_p[:-1,:,12:14]=normal
        self.dual_p[:-1,:,14]=eta
        return aux,terminal,self.dual_p.reshape(self.horizon+1,-1)

    def support(self,aux):
        lam=aux[...,:4]
        return np.einsum('nmk,mki->nmi',lam,self.A),np.einsum('nmk,mk->nm',lam,self.b)

    def store(self,ext_inputs,terminal_pose):
        self.last_terminal=terminal_pose[:3].copy()
        self.duals=ext_inputs[:,3:].reshape(self.horizon,SLOTS,DUALS).copy()
        normals,eta=self.support(self.duals)
        angle=np.unwrap(np.arctan2(normals[...,1],normals[...,0]),axis=0)
        self.previous=np.stack((angle,eta),axis=-1)
        return self.duals

    def audit(self,poses,aux,slacks,sat):
        # Stage 0 and terminal N have no dual geometry. The latter uses the
        # paired frozen terminal SAT policy in both arms.
        normals,eta=self.support(aux)
        n=normals[1:,:self.count]
        active_aux=aux[1:,:self.count]
        lengths=np.linalg.norm(n,axis=-1)
        c,s=np.cos(poses[1:-1,2,None]),np.sin(poses[1:-1,2,None])
        body=np.stack((c*n[...,0]+s*n[...,1],-s*n[...,0]+c*n[...,1]),axis=-1)
        stationarity=float(np.max(abs(body+active_aux[...,4:]@G)))
        norm_error=float(np.max(abs(lengths-1)))
        nonnegative=float(max(0.,-active_aux.min()))
        self.stationarity_peak=max(self.stationarity_peak,stationarity)
        self.norm_error_peak=max(self.norm_error_peak,norm_error)
        self.nonnegative_violation_peak=max(self.nonnegative_violation_peak,nonnegative)
        collapsed=lengths<COLLAPSE_TOL
        self.norm_min=min(self.norm_min,float(lengths.min()))
        self.collapse_nodes+=int(collapsed.sum())
        self.collapse_contact_nodes+=int(np.count_nonzero(collapsed & (sat[:-1]<=0.)))
        self.near_zero_all_dual_nodes+=int(np.count_nonzero(np.max(abs(active_aux),axis=-1)<COLLAPSE_TOL))
        stage_slacks=slacks[:(self.horizon-1)*(SLOTS+WALL_SLOTS)].reshape(self.horizon-1,-1)
        points=poses[1:-1,None,:2]-self.centers[None]
        gap=(np.einsum('nmi,nmi->nm',points,n)-eta[1:,:self.count]
             -active_aux[...,4:]@BODY_LIMITS-self.margins)
        true_residual=float(max(0.,-(gap+stage_slacks[:,:self.count]).min()))
        return stationarity,true_residual,float(lengths.min())
