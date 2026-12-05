"""Closed-loop zero-to-fifty update comparison on matched and flipped physical families."""
import json
from pathlib import Path

from learner import FIRST_RATE, LATER_RATE, fit_folder, load_model, run_grid
from compare import DECISIONS, N, World, choose, moves, observe, options, packed, read, sha, tip
from models import tensor
import numpy as np
import torch

ATTEMPTS = 51
PATH_ATTEMPTS = 6


@torch.no_grad()
def forecasts(model, params, evidence, start, motors):
    # Each candidate is one fixed motor command for eight 20-ms intervals.
    u=tensor(motors)
    s=tensor(start)[:,None,:].expand(-1,u.shape[1],-1)
    for _ in range(8):
        x=model.scale.inputs(s,u)
        s=s+model.scale.increment(model.predict(x,params,evidence))
    return tip(s[:,:,:3].numpy()).astype(np.float32)


def adapt(model, params, states, motors, rate, evidence=None):
    states, motors=tensor(states),tensor(motors)
    x=model.scale.inputs(states[:,:-1],motors)
    y=model.scale.targets(states)
    params=tuple(p.detach().requires_grad_(True) for p in params)
    updated=model.update(params,x,y,rate,evidence=evidence)
    return tuple(p.detach() for p in updated)


def evaluate_panel(model, panel, kind, attempts=ATTEMPTS):
    n=len(panel["rest"])
    states=np.empty((attempts,n,DECISIONS+1,11))
    commands=np.empty((attempts,n,DECISIONS,3))
    choices=np.empty((attempts,n,DECISIONS),dtype=np.int16)
    predictions=np.empty((attempts,n,DECISIONS,N,2),dtype=np.float32)
    paths=np.empty((min(PATH_ATTEMPTS,attempts),n,DECISIONS*8+1,2))
    standard=np.empty((2,n,2),dtype=np.float32)
    standard_off=np.empty((n,2),dtype=np.float32)
    evidence_values=np.zeros(n,dtype=np.float32)
    for start in range(0,n,8):
        ix=slice(start,min(start+8,n))
        rows=range(ix.start,ix.stop)
        local=np.arange(len(rows))
        worlds=[World(kind,panel["x"][i],panel["y"][i],panel["init"][i,4:6]) for i in rows]
        goals=panel["goal"][ix]
        theta=tuple(p.detach() for p in model.initial(len(rows)))
        cue=model.evidence(panel["trace"][ix],panel["probe"][ix])
        if cue is not None: evidence_values[ix]=cue.numpy()
        for t in range(attempts):
            if t==1:
                theta=adapt(model,theta,panel["trace"][ix],panel["probe"][ix],FIRST_RATE)
            elif t>1:
                theta=adapt(model,theta,last_support,last_motors,LATER_RATE,evidence=cue)
            memory=cue if t>0 else None
            state=panel["rest"][ix].copy()
            states[t,ix,0]=state
            if t<2:
                fixed=panel["standard_cmd"][ix,None,:]
                standard[t,ix]=forecasts(model,theta,memory,observe(state),fixed)[:,0]
                if t==1:
                    standard_off[ix]=forecasts(model,theta,None,observe(state),fixed)[:,0]
            if t<PATH_ATTEMPTS: paths[t,ix,0]=tip(state[:,1:4])
            for k in range(DECISIONS):
                pool=options(state,goals,panel["angles"][ix,k],panel["amps"][ix,k])
                pred=forecasts(model,theta,memory,observe(state),pool)
                picked=choose(pred,goals)
                cmd=pool[local,picked]
                observed=moves(worlds,state,cmd)
                if k==0:
                    last_support=observe(np.concatenate((state[:,None],observed),axis=1))
                    last_motors=np.repeat(cmd[:,None],8,axis=1)
                commands[t,ix,k]=cmd
                choices[t,ix,k]=picked
                predictions[t,ix,k]=pred
                state=observed[:,-1]
                states[t,ix,k+1]=state
                if t<PATH_ATTEMPTS:
                    paths[t,ix,1+8*k:1+8*(k+1)]=tip(observed[:,:,1:4])
    assert np.isfinite(predictions).all() and np.isfinite(states).all() and np.isfinite(standard).all()
    np.testing.assert_array_equal(choices,np.linalg.norm(predictions-panel["goal"][:,None,None],axis=-1).argmin(-1))
    np.testing.assert_allclose(np.diff(states[:,:,:,0],axis=2),.16,atol=1e-9)
    np.testing.assert_allclose(paths[:,:,::8],tip(states[:len(paths),:,:,1:4]),atol=1e-12)
    if model.response is None:
        np.testing.assert_array_equal(standard[1],standard_off)
    return dict(states=states,commands=commands,choices=choices,first_pool=predictions[:,:,0],
                all_predictions=predictions,paths=paths,standard_predictions=standard,
                standard_off=standard_off,evidence_values=evidence_values)


def evaluate_fit(root, rep, family, arch, method):
    torch.set_num_threads(1)
    folder=fit_folder(root,rep,family,arch,method)
    checkpoint=folder/"step2400.pt"
    panel_path=folder.parent/"test.npz"
    screen_path=root/"screen.json"
    screen=json.loads(screen_path.read_text())
    kind=screen["selected"]
    assert kind in ("direction","inertia","spring")
    out=folder/"results.npz"
    signature=dict(checkpoint=sha(checkpoint),panel=sha(panel_path),screen=sha(screen_path),
                   learning=sha(Path(__file__).with_name("learner.py")),evaluation=sha(Path(__file__)))
    if out.is_file():
        with np.load(out) as prior:
            if all(prior[k].item()==v for k,v in signature.items()): return
        raise ValueError(f"Inputs changed for existing result: {folder}")
    panel=read(panel_path)
    model=load_model(checkpoint)
    result=evaluate_panel(model,panel,kind)
    packed(out,**result,**signature)


if __name__=="__main__":
    run_grid(evaluate_fit)
