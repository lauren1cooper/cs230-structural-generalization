"""Physical comparisons on the shared three-link arm. Coefficients never enter learned predictors."""
from pathlib import Path
import sys, copy
import numpy as np
import mujoco
from mujoco import rollout
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"brake_transfer_screen"))
from physics import template, tip
from screen import initial_pose
sys.path.insert(0,str(ROOT.parent/"brake_ten_reach"))
from panel import pool_at
MECHANISMS=("direction","spring","inertia")
RULES=("direct","reverse")
N=32
DECISIONS=12
GEAR=template(False).actuator_gear[:,0].copy()
CONTROL=int(mujoco.mjtState.mjSTATE_CTRL)|int(mujoco.mjtState.mjSTATE_QFRC_APPLIED)
def second(x,rule):
    return x if rule=="direct" else -x if rule=="reverse" else 0.
def params(kind,x,y):
    if kind=="direction":return 1.8*x,1.8*y
    if kind=="spring":return 1.25+x,1.25+y
    if kind=="inertia":return .25+.23*x,.25+.23*y
    raise ValueError(kind)
def release(q):
    return np.r_[0.,q,tip(q),np.zeros(5)]
def starts(rng,mirror):
    q=initial_pose(rng,mirror)
    xy=tip(q); u=xy.copy();u[1]+=.02
    bend=-np.arccos((np.linalg.norm(u)/.12-1)/2)
    if mirror:bend=-bend
    above=np.array([np.arctan2(u[1],u[0])-bend,bend,bend])
    np.testing.assert_allclose(tip(above),u,atol=1e-12)
    target=u+[0,.10]
    assert np.linalg.norm(target)<.36
    return release(q),release(above),target
class World:
    def __init__(self,kind,x,y,anchor):
        self.kind=kind;self.a,self.b=params(kind,x,y)
        self.model=copy.copy(template(False))
        self.model.dof_damping[3:5]=2. if kind=="direction" else .6
        if kind=="spring":
            self.model.jnt_stiffness[3:5]=[self.a,self.b]
            self.model.qpos_spring[3:5]=anchor
        if kind=="inertia":self.model.dof_armature[3:5]=[self.a,self.b]
        self.data=mujoco.MjData(self.model)
        if kind=="inertia":
            # MuJoCo caches the diagonal mass of these simple slider DOFs.
            mujoco.mj_setConst(self.model,self.data)
            np.testing.assert_allclose(self.model.dof_M0[3:5],.05+np.array([self.a,self.b]),atol=1e-12)
    def move(self,state,motor):
        return moves([self],state,motor)
def moves(worlds,state,motor):
    # Accept one common world for many candidates, or one world per trajectory.
    motor=np.asarray(motor);state=np.broadcast_to(state,(len(motor),11)).copy()
    models=worlds[0].model if len(worlds)==1 else [w.model for w in worlds]
    if worlds[0].kind=="direction":
        a=np.array([w.a for w in worlds]);b=np.array([w.b for w in worlds])
        controls=np.zeros((len(motor),10,8));controls[:,:,:3]=motor[:,None]
        record=[]
        for k in range(8):
            controls[:,:,6]=(b*state[:,10])[:,None];controls[:,:,7]=(a*state[:,9])[:,None]
            raw,_=rollout.rollout(models,worlds[0].data,initial_state=state,control=controls,control_spec=CONTROL)
            state=raw[:,-1].copy();record.append(state)
        out=np.stack(record,axis=1)
    else:
        raw,_=rollout.rollout(models,worlds[0].data,initial_state=state,control=np.repeat(motor[:,None],80,axis=1))
        out=raw[:,9::10]
    if not np.isfinite(out).all() or np.max(np.abs(np.diff(out[:,:,0],axis=1)-.02))>1e-9:
        raise ValueError("Invalid simulated movement")
    return out
def observe(states):
    return states[...,[1,2,3,6,7,8]]
def right(q):
    q=np.atleast_2d(q)
    cmd,_=pool_at(q,tip(q)+[1.,0.],np.array([0.]),np.array([.70]),GEAR)
    return cmd[:,0]
def innovations(rng):
    angles=[];amps=[]
    for k in range(DECISIONS):
        angles.append(np.r_[0.,np.deg2rad(-65+130*(rng.permutation(N-1)+rng.random(N-1))/(N-1))])
        amps.append(np.r_[0.,(rng.permutation(N-1)+rng.random(N-1))/(N-1)])
    return np.array(angles),np.array(amps)
def options(state,goal,angles,amps):
    return pool_at(state[:,1:4],goal,angles,amps,GEAR)[0]
def levels(rng):
    lo=rng.uniform(.55,.97);hi=rng.uniform(.08,.48)
    return [-lo,-hi,hi,lo]

