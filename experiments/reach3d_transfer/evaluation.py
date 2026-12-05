"""Evaluate every complete fit on the same independent paired test worlds."""
import numpy as np
import torch
from training import load_model, read, grid, sha, folder_for, tensor, private_weights
from worlds import HERE, DECISIONS, physics, save

ATTEMPTS=51


@torch.no_grad()
def forecast(model,weights,cue,state,commands):
    q=tensor(state)[:,None,:].expand(-1,commands.shape[1],-1)
    u=tensor(commands)
    for _ in range(8):
        delta=model.predict(model.scale.inputs(q,u),weights,cue)
        q=q+model.scale.increment(delta)
    return physics.hand(q.numpy())


def adapt(model,w,cue,trace,motors,rate):
    s=tensor(trace)
    x=model.scale.inputs(s[:,:-1],tensor(motors)); y=model.scale.targets(s)
    params=tuple(p.detach().requires_grad_(True) for p in w)
    return tuple(p.detach() for p in model.update(params,x,y,cue,rate))


def evaluate(job):
    torch.set_num_threads(1)
    directory=folder_for(*job)
    checkpoint=directory/"step2400.pt"
    panel=directory.parent/"test.npz"
    signature=[sha(path) for path in (checkpoint,panel,__file__,HERE/"training.py",HERE/"worlds.py")]
    out=directory/"results.npz"
    if out.exists():
        with np.load(out) as f: np.testing.assert_array_equal(f["signature"],signature)
        return
    model=load_model(checkpoint); d=read(panel)
    rest,goal=d["rest"],d["goal"]
    n=len(rest); ids=np.arange(n)
    w=tuple(p.detach() for p in private_weights(model.graph,n))
    cue=model.evidence(d["trace"],d["probe"])
    ends=np.empty((ATTEMPTS,n,3)); first=np.empty((ATTEMPTS,n,32,3),np.float32)
    cmds=np.empty((ATTEMPTS,n,DECISIONS,4)); choices=np.empty((ATTEMPTS,n,DECISIONS),np.uint8)
    path=np.empty((6,n,97,3)); joint_path=np.empty((n,97,8))
    std=np.empty((2,n,3))
    for t in range(ATTEMPTS):
        s=rest.copy()
        if t==1:
            w=adapt(model,w,None,d["trace"],d["probe"],.01)
        if t>=2:
            w=adapt(model,w,cue,previous,motors,.001)
        e=cue if t else None
        if t<2:
            std[t]=forecast(model,w,e,s,d["standard_cmd"][:,None])[:,0]
            if t==1: off=forecast(model,w,None,s,d["standard_cmd"][:,None])[:,0]
        if t<6: path[t,:,0]=physics.hand(s)
        if t==1: joint_path[:,0]=s
        for k in range(DECISIONS):
            pool=physics.candidates(s,goal,int(d["pool_seeds"][k]))
            pred=forecast(model,w,e,s,pool)
            if not np.isfinite(pred).all(): raise FloatingPointError((job,t,k))
            idx=np.linalg.norm(pred-goal[:,None],axis=-1).argmin(1)
            cmd=pool[ids,idx]
            obs=physics.rollout(s,cmd,"inertia",d["x"],d["y"],physics.hand(rest))
            if k==0:
                first[t]=pred
                previous=np.concatenate((s[:,None],obs),axis=1)
                motors=np.repeat(cmd[:,None],8,axis=1)
            cmds[t,:,k]=cmd; choices[t,:,k]=idx
            if t<6: path[t,:,1+8*k:9+8*k]=physics.hand(obs)
            if t==1: joint_path[:,1+8*k:9+8*k]=obs
            s=obs[:,-1]
        ends[t]=physics.hand(s)
    error=1000*np.linalg.norm(first[:,:,1:]-d["candidate_truth"][None,:,1:],axis=-1).mean(-1)
    save(out,signature=signature,ends=ends,first_pred=first,prediction_mm=error,
         paths=path,joints=joint_path[:,::8],joint_path=joint_path,
         standard_predictions=std,standard_off=off,choices=choices,controls=cmds)
    print("Evaluated",*job,flush=True)


if __name__=="__main__":
    grid(evaluate)

