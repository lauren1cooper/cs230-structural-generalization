"""Gravity-compensated spatial arm with a three-axis shoulder and elbow hinge.

The upper arm and forearm are uniform slender rods. Joint rotor inertias and
viscous joint friction are constant. A 50 g point load and the selected world
law act at the hand. Angles are in radians, motor commands are torques in Nm,
and global x, y, z denote lateral, forward, and upward displacement in metres.
"""
from __future__ import annotations

import numpy as np

DT = 0.020
LINKS = (0.27, 0.24)
LINK_MASS = (0.45, 0.35)
ROTOR = np.array([0.008, 0.009, 0.005, 0.005])
DAMPING = np.array([0.055, 0.055, 0.035, 0.035])
TORQUE_LIMIT = np.array([1.25, 1.25, .75, .85])
HANDLE_MASS = 0.05
SUBSTEPS = {"drag": 1,"inertia": 1,"spring": 1,"friction": 4}
RADIUS = 0.010
FRICTION_SPEED = 0.020
LAWS = {"drag": (2., 1.8), "inertia": (.25, .23), "spring": (10., 9.), "friction": (.45, .40)}
# 0 and 1 are development configurations. 2 and 3 are separate test configurations.
POSTURES = np.array([[1.5, -.82, .28, 1.72], [1.64, -.76, -.35, 1.82],
                     [1.55, -.89, -.24, 1.77], [1.6, -.72, .33, 1.88]])
OFFSETS = np.array([[-.045,.075,.045], [.045,.075,.045],
                    [-.045,.075,-.045], [.045,.075,-.045]])


def initial_state(posture=0):
    """A named posture, or an arbitrary (...,4) array of joint angles, at rest."""
    q = POSTURES[posture] if isinstance(posture, (int, np.integer)) else np.asarray(posture, float)
    if q.shape[-1:] != (4,):
        raise ValueError("Expected four joint angles.")
    return np.concatenate([q, np.zeros_like(q)], axis=-1)


def _geometry(q, rates=None):
    """Cartesian rod vectors and derivatives. J is arranged (Cartesian,joint)."""
    a,e,r,b = np.moveaxis(q, -1, 0)
    ca,ce,cr,cb = [np.cos(x)[...,None] for x in (a,e,r,b)]
    sa,se,sr,sb = [np.sin(x)[...,None] for x in (a,e,r,b)]
    zero = np.zeros_like(ca)
    radial = np.concatenate([ca,sa,zero], axis=-1)
    tangent = np.concatenate([-sa,ca,zero], axis=-1)
    z = np.array([0.,0.,1.])
    upper = ce*radial + se*z
    meridian = -se*radial + ce*z
    bend = cr*meridian + sr*tangent
    roll = -sr*meridian + cr*tangent
    lower = cb*upper + sb*bend
    elbow = LINKS[0]*upper
    pos = elbow + LINKS[1]*lower
    if rates is None:
        return elbow, pos
    upper_a = ce*tangent
    bend_a = -cr*se*tangent - sr*radial
    flat = np.zeros_like(upper)
    je = LINKS[0]*np.stack([upper_a,meridian,flat,flat],axis=-1)
    jl = LINKS[1]*np.stack([cb*upper_a+sb*bend_a, cb*meridian-sb*cr*upper,
                            sb*roll, -sb*upper+cb*bend],axis=-1)
    jac = je+jl
    if rates is False:
        return pos, jac
    da,de,dr,db = [x[...,None] for x in np.moveaxis(rates,-1,0)]
    du = da*upper_a + de*meridian
    dm = -da*se*tangent-de*upper
    dt = -da*radial
    dw = cr*dm+sr*dt+dr*roll
    ddu = -ce*da**2*radial-2*se*de*da*tangent-de**2*upper
    ddm = se*da**2*radial-2*ce*de*da*tangent-de**2*meridian
    ddw = cr*ddm-sr*da**2*tangent+2*dr*(-sr*dm+cr*dt)-dr**2*bend
    ddl = cb*ddu+sb*ddw+2*db*(-sb*du+cb*dw)-db**2*lower
    return pos,je,jl,jac,LINKS[0]*ddu,LINKS[1]*ddl


def hand(state):
    return _geometry(np.asarray(state)[...,:4])[1]


def joints(state):
    elbow,pos=_geometry(np.asarray(state)[...,:4])
    return np.stack([np.zeros_like(pos),elbow,pos],axis=-2)


def goals(state):
    return hand(state)[...,None,:]+OFFSETS


def jacobian(state):
    return _geometry(np.asarray(state)[...,:4],False)[1]


def _transpose(j):
    return j.swapaxes(-1,-2)


def _mv(m,v):
    return (m @ v[...,None])[...,0]


def _physical_terms(state, name, h, v, anchor):
    q,qd=state[...,:4],state[...,4:]
    pos,je,jl,j,be,bl=_geometry(q,qd)
    vhand=_mv(j,qd)
    # Integrating velocity squared along a uniform rod is exact using its
    # midpoint and the end-to-end difference divided by sqrt(12).
    jm=je+0.5*jl
    coefficients=(LINK_MASS[0]/3.,LINK_MASS[1],LINK_MASS[1]/12.)
    jacobians=(je,jm,jl)
    biases=(be,be+0.5*bl,bl)
    m=sum(w*(_transpose(k)@k) for w,k in zip(coefficients,jacobians))+np.diag(ROTOR)
    bias=sum(w*_mv(_transpose(k),c) for w,k,c in zip(coefficients,jacobians,biases))
    vertical,horizontal=np.broadcast_arrays(v,h)
    strength=np.stack([horizontal,horizontal,vertical],axis=-1)
    mid,scale=LAWS[name]
    coeff=mid+scale*strength
    mass=HANDLE_MASS+coeff if name=="inertia" else HANDLE_MASS
    weighted_j=j*mass[...,None] if name=="inertia" else j*mass
    m=m+_transpose(j)@weighted_j
    bias=bias+_mv(_transpose(weighted_j),be+bl)
    if name=="drag":
        force=-coeff*vhand
    elif name=="spring":
        force=-coeff*(pos-anchor)
    elif name=="friction":
        plane_speed=np.sqrt(np.sum(vhand[...,:2]**2,axis=-1)+FRICTION_SPEED**2)
        normal_speed=np.sqrt(vhand[...,2]**2+FRICTION_SPEED**2)
        denominator=np.stack([plane_speed,plane_speed,normal_speed],axis=-1)
        force=-coeff*vhand/denominator
    else:
        force=np.zeros_like(pos)
    return m,bias,_mv(_transpose(j),force)


def _derivative(state,action,mechanism,h,v,anchor):
    inertia,bias,load=_physical_terms(state,mechanism,h,v,anchor)
    velocity=state[...,4:]
    rhs=action+load-bias-DAMPING*velocity
    acceleration=np.linalg.solve(inertia,rhs[...,None])[...,0]
    return np.concatenate([velocity,acceleration],axis=-1)


def _integrate(state,action,mechanism,h,v,anchor,dt):
    # Classical RK4; the physical step is independent of 20 ms sensor sampling.
    k1=_derivative(state,action,mechanism,h,v,anchor)
    k2=_derivative(state+(.5*dt)*k1,action,mechanism,h,v,anchor)
    k3=_derivative(state+(.5*dt)*k2,action,mechanism,h,v,anchor)
    k4=_derivative(state+dt*k3,action,mechanism,h,v,anchor)
    return state+(dt/6.)*(k1+2*k2+2*k3+k4)



def rollout(state,action,mechanism,horizontal,vertical,anchor,steps=8):
    """Hold the motor command constant; return one state per 20 ms sample.

    All leading dimensions must be mutually broadcastable, including world
    parameters and the spring's reference position. A state has eight entries.
    """
    if mechanism not in LAWS or steps<1:
        raise ValueError("Unknown mechanism or empty rollout.")
    state=np.asarray(state,float); action=np.asarray(action,float)
    h=np.asarray(horizontal,float); v=np.asarray(vertical,float)
    anchor=np.asarray(anchor,float)
    if np.any(np.abs(action)>TORQUE_LIMIT+1e-8):
        raise ValueError("Motor command exceeds the joint torque limits.")
    shape=np.broadcast_shapes(state.shape[:-1],action.shape[:-1],h.shape,v.shape,anchor.shape[:-1])
    state=np.broadcast_to(state,(*shape,8))
    out=np.empty((*shape,steps,8))
    for i in range(steps):
        for _ in range(SUBSTEPS[mechanism]):
            state=_integrate(state,action,mechanism,h,v,anchor,DT/SUBSTEPS[mechanism])
        out[...,i,:]=state
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite simulated state.")
    return out


def _goal_forces(state,goal):
    pos,j=_geometry(state[...,:4],False)
    velocity=_mv(j,state[...,4:])
    return 48.*(goal-pos)-6.*velocity,j


def nominal_command(state,goal):
    """Goal-directed torque independent of the mechanism and hidden load."""
    state=np.asarray(state,float)
    force,j=_goal_forces(state,np.asarray(goal,float))
    return np.clip(_mv(_transpose(j),force)-.025*state[...,4:],-TORQUE_LIMIT,TORQUE_LIMIT)


def candidates(state,goal,seed,n=32):
    """Index 0 coasts, index 1 applies the unjittered feedback torque.

    Other torques vary the gain and add forces in independent directions.
    A scalar seed shares the perturbations across all rows of a batch.
    """
    if n<2:
        raise ValueError("At least two commands required.")
    state=np.asarray(state,float)
    force,j=_goal_forces(state,np.asarray(goal,float))
    rng=np.random.default_rng(seed)
    direction=rng.normal(size=(n,3))
    direction/=np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1e-12)
    magnitude=rng.uniform(.12,2.,size=(n,1))
    gain=rng.uniform(.1,1.8,size=(n,1))
    proposals=gain*force[...,None,:]+magnitude*direction
    commands=proposals@j-.025*state[...,None,4:]
    commands[...,0,:]=0
    commands[...,1,:]=_mv(_transpose(j),force)-.025*state[...,4:]
    return np.clip(commands,-TORQUE_LIMIT,TORQUE_LIMIT)


def planner(state,goal,actions,mechanism,horizontal,vertical,anchor,objective="occupancy",remaining=125):
    """Physically privileged MPC reference, sharing candidates with learned planners."""
    if objective not in ("occupancy","endpoint"):
        raise ValueError("Unknown planner.")
    h=np.asarray(horizontal)[...,None]; v=np.asarray(vertical)[...,None]
    anchor=np.asarray(anchor)[...,None,:]
    path=rollout(np.asarray(state)[...,None,:],actions,mechanism,h,v,anchor)
    target=np.asarray(goal)[...,None,None,:]
    ds=np.linalg.norm(hand(path)-target,axis=-1)
    endpoint=ds[...,-1]
    if objective=="endpoint":
        return np.argmin(endpoint,axis=-1)
    count=(ds<=RADIUS).sum(axis=-1)
    if remaining>1:
        coast=rollout(path[...,-1,:],np.zeros(4),mechanism,h,v,anchor)
        count+=(np.linalg.norm(hand(coast)-target,axis=-1)<=RADIUS).sum(axis=-1)
    return np.argmin(np.where(count==count.max(axis=-1,keepdims=True),endpoint,np.inf),axis=-1)

