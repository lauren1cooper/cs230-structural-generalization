"""Source-fitted lateral cue and direct Cartesian endpoint predictor.

Learner functions accept joint histories and motor commands only. Kinematics map
observable angles to Cartesian positions and velocities. No hidden load labels.
"""
import numpy as np
from prediction_diagnosis import worlds

def ridge(x,y,ridge_weight):
    return np.linalg.solve(x.T@x + ridge_weight*np.eye(x.shape[1]), x.T@y)


def probe_input(trace,probe):
    return np.concatenate([trace[:,0,:4],probe[:,0]],axis=-1)


def displacement(trace):
    return (worlds.physics.hand(trace[:,-1])-worlds.physics.hand(trace[:,0]))[:,0]


class PostureCue:
    def fit(self,trace,probe):
        a=probe_input(trace,probe)
        self.center=a.mean(0)
        obs=displacement(trace)
        self.neutral=obs.mean()
        self.coef=ridge(a-self.center,obs-self.neutral,.1)
        residual=obs-self.neutral-(a-self.center)@self.coef
        self.scale=max(1e-8,float(residual.std()))
        return self

    def predict(self,trace,probe):
        return (displacement(trace)-self.neutral-(probe_input(trace,probe)-self.center)@self.coef)/self.scale


class EndpointMap:
    """Ridge regression predicts 160 ms hand displacement, conditional on a probe."""
    def motion(self,state,command):
        jac=worlds.physics.jacobian(state)
        vel=state[...,4:]
        hand_velocity=(jac@vel[...,None])[...,0]
        hand_force=(np.linalg.pinv(jac.swapaxes(-1,-2))@command[...,None])[...,0]
        return np.concatenate([command,hand_force,vel,hand_velocity],axis=-1)

    def inputs(self,state,command,cue):
        motion=self.motion(state,command)/self.motion_sd
        posture=(state[...,:4]-self.center)/self.posture_sd
        interactions=posture[...,None]*motion[...,None,:]
        base=np.concatenate([motion,interactions.reshape((*motion.shape[:-1],-1))],axis=-1)
        return np.concatenate([base,motion*cue[...,None]],axis=-1)

    def fit(self,lower,probe,upper,query):
        state=upper[:,0];command=query[:,0]
        self.cue=PostureCue().fit(lower,probe)
        c=self.cue.predict(lower,probe)
        self.center=state[:,:4].mean(0)
        self.posture_sd=np.maximum(state[:,:4].std(0),.1)
        self.motion_sd=np.maximum(self.motion(state,command).std(0),.1)
        x=self.inputs(state,command,c)
        y=worlds.physics.hand(upper[:,-1])-worlds.physics.hand(state)
        self.coef=ridge(x,y,1.)
        return self

    def forecast(self,state,commands,cue):
        shape=commands.shape[:-1]
        arrays=np.broadcast_to(state[:,None],(*shape,8))
        c=np.broadcast_to(cue[:,None],shape)
        return worlds.physics.hand(arrays)+self.inputs(arrays,commands,c)@self.coef
