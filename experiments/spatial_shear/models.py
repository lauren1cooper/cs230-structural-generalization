"""Source-only dynamics prediction for the spatial shear experiments (CPU, PyTorch).

Every model predicts normalized one-step changes in observed joint angles/speeds.
GrBAL differentiates through one world-specific full-parameter gradient step on
8 transitions and scores the next 16 from the same source window. Supervised
training uses all 24 transitions directly and receives the same update at test.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SUPPORT, QUERY = 8, 16
WINDOW = SUPPORT + QUERY


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cpu")


def _arrays(data):
    s,a = np.asarray(data["states"], np.float32), np.asarray(data["actions"], np.float32)
    ids = np.asarray(data["world_ids"]).reshape(-1)
    if (a.ndim != 3 or a.shape[2] not in (2,3) or a.shape[1] < WINDOW
            or s.shape != (a.shape[0],a.shape[1]+1,2*a.shape[2]) or len(s) != len(ids)
            or not len(ids) or not np.isfinite(s).all() or not np.isfinite(a).all()):
        raise ValueError("Need finite trajectories [E,T+1,2J], commands [E,T,J] and IDs [E].")
    return s,a,ids


class Scale:
    def __init__(self, values):
        self.values = {k: tensor(v) for k,v in values.items()}

    @classmethod
    def fit(cls,s,a):
        values = {}
        for name,arr in (("input",np.concatenate((s[:,:-1],a),-1)), ("delta",np.diff(s,axis=1))):
            values[name+"_mean"] = arr.mean(axis=(0,1),dtype=np.float64)
            values[name+"_std"] = np.maximum(arr.std(axis=(0,1),dtype=np.float64),1e-6)
        return cls(values)

    def inputs(self,s,a):
        return (torch.cat((s,a),dim=-1)-self.values["input_mean"])/self.values["input_std"]

    def targets(self,s):
        return (s[:,1:]-s[:,:-1]-self.values["delta_mean"])/self.values["delta_std"]

    def increment(self,d):
        return d*self.values["delta_std"]+self.values["delta_mean"]


def linear(x,w,b):
    """Apply an ordinary linear layer or a private set of weights for each case."""
    if w.ndim==2:
        return F.linear(x,w,b)
    # flatten worlds' candidates/times and graph nodes, retaining the world dimension
    y=torch.bmm(x.reshape(x.shape[0],-1,x.shape[-1]),w.transpose(1,2))+b[:,None]
    return y.reshape(*x.shape[:-1],w.shape[1])


class Dynamics(nn.Module):
    def __init__(self,joints,arch):
        super().__init__()
        self.joints,self.arch=joints,arch
        if arch=="mlp":
            self.layers=nn.ModuleList([nn.Linear(3*joints,32),nn.Linear(32,32),nn.Linear(32,2*joints)])
        elif arch=="graph":
            h=21
            self.layers=nn.ModuleList([nn.Linear(3,h),nn.Linear(3*h,h),nn.Linear(h,2)])
        else:
            raise ValueError(arch)

    def forward(self,x,params=None):
        w1,b1,w2,b2,w3,b3 = tuple(self.parameters()) if params is None else params
        if self.arch=="mlp":
            h=linear(x,w1,b1).relu()
            return linear(linear(h,w2,b2).relu(),w3,b3)
        # Each segment inherits the measured angle, speed, and command at its
        # incoming joint. The open chain and the direction of each joint are given.
        j=self.joints
        x=x.reshape(*x.shape[:-1],3,j).transpose(-2,-1)
        h=linear(x,w1,b1).relu()
        for _ in range(2):
            parent=F.pad(h[...,:-1,:],(0,0,1,0))
            child=F.pad(h[...,1:,:],(0,0,0,1))
            # The joint update is W_self h_i + W_parent h_(i-1) + W_child h_(i+1)
            # followed by a nonlinearity. Matrix blocks learn different directions.
            h=h+linear(torch.cat((h,parent,child),-1),w2,b2).relu()
        output=linear(h,w3,b3)
        return output.transpose(-2,-1).reshape(*output.shape[:-2],2*j)


def private_weights(model,n):
    return tuple(p.unsqueeze(0).expand(n,*p.shape) for p in model.parameters())


def adapt_weights(model,params,x,y,lr,training):
    before=(model(x,params)-y).square().mean((1,2)).sum()
    gradients=torch.autograd.grad(before,params,create_graph=training)
    return tuple(p-lr*g for p,g in zip(params,gradients))


class Predictor:
    def __init__(self,model,scale,inner_lr):
        self.model,self.scale,self.inner_lr=model,scale,inner_lr

    def adapt(self,states,actions):
        s,a=tensor(states),tensor(actions)
        if a.ndim==2:
            a,s=a[None],s[None]
        if a.ndim!=3 or s.shape!=(a.shape[0],a.shape[1]+1,2*self.model.joints) or a.shape[2]!=self.model.joints:
            raise ValueError("Expected E+1 states and E action pairs per context")
        # Allow callers even under inference_mode, which disables autograd more
        # strongly than no_grad. The adaptation gradient is intentionally local.
        with torch.inference_mode(False),torch.enable_grad():
            params=private_weights(self.model,len(s))
            if a.shape[1]:
                params=adapt_weights(self.model,params,self.scale.inputs(s[:,:-1],a),
                                     self.scale.targets(s),self.inner_lr,False)
        return Context(self,tuple(p.detach() for p in params))


class Context:
    def __init__(self,predictor,params):
        self.predictor,self.params=predictor,params

    def select(self,indices):
        i=torch.as_tensor(indices,dtype=torch.long).reshape(-1)
        return Context(self.predictor,tuple(p.index_select(0,i) for p in self.params))

    @torch.no_grad()
    def rollout(self,initial,actions):
        s,a=tensor(initial),tensor(actions)
        single=s.ndim==1
        if single:
            s,a=s[None],a[None]
        if a.ndim!=4 or (a.shape[0],a.shape[-1])!=(s.shape[0],self.predictor.model.joints):
            raise ValueError("Expected commands [B,P,H,J] and initial states [B,2J]")
        if s.shape[0]!=self.params[0].shape[0]:
            raise ValueError("Adaptation and forecast case counts differ")
        scale=self.predictor.scale
        s=s[:,None,:].expand(-1,a.shape[1],-1)
        result=[]
        for i in range(a.shape[2]):
            s=s+scale.increment(self.predictor.model(scale.inputs(s,a[:,:,i]),self.params))
            result.append(s)
        result=torch.stack(result,dim=2).numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite dynamics forecast")
        return result[0] if single else result


def _tip(state):
    angles=np.cumsum(state[...,:state.shape[-1]//2],axis=-1)
    return .12*np.stack((np.cos(angles).sum(-1),np.sin(angles).sum(-1)),axis=-1)


def validate(predictor,validation,tip_fn):
    states,actions,ids=_arrays(validation)
    scores=[]
    for i in range(0,len(states),64):
        s,a=states[i:i+64,:WINDOW+1],actions[i:i+64,:WINDOW]
        context=predictor.adapt(s[:,:SUPPORT+1],a[:,:SUPPORT])
        forward=context.rollout(s[:,SUPPORT],a[:,None,SUPPORT:])[:,0,-1]
        errors=100*np.linalg.norm(tip_fn(forward)-tip_fn(s[:,-1]),axis=-1)
        scores.extend(errors.tolist())
    means={str(k):float(np.mean(np.asarray(scores)[ids==k])) for k in np.unique(ids)}
    return float(np.mean(list(means.values()))),means


def save_json(path,value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2),encoding="utf-8")
    os.replace(tmp,path)


def fit(train,val,arch,method,seed,folder,*,updates=1200,inner_lr=.03,batch_size=8,
        checkpoints=None,outer_lr=.001,tip_fn=None,known=None):
    """Train one seed/model and return a Predictor restored to the best validation checkpoint."""
    if method not in ("supervised","grbal") or arch not in ("mlp","graph"):
        raise ValueError(f"Unknown condition {arch}/{method}")
    if updates<1 or batch_size<1 or inner_lr<0:
        raise ValueError("Invalid training budget")
    checkpoints=set(checkpoints if checkpoints is not None else [max(1,updates//3),max(1,2*updates//3),updates])
    if not checkpoints or min(checkpoints)<1 or max(checkpoints)>updates:
        raise ValueError("Invalid checkpoint schedule")
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    states,actions,ids=_arrays(train)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rand=np.random.default_rng(seed)
    j=actions.shape[-1]
    model=Dynamics(j,arch)
    scale=Scale.fit(states,actions)
    pred=Predictor(model,scale,inner_lr)
    x,y=scale.inputs(tensor(states[:,:-1]),tensor(actions)),scale.targets(tensor(states))
    optimizer=torch.optim.Adam(model.parameters(),lr=outer_lr)
    tip_fn=tip_fn or _tip
    best=float("inf")
    metrics=[]
    start_time=time.perf_counter()
    with (folder/"history.csv").open("w",newline="",encoding="utf-8") as f:
        log=csv.writer(f)
        log.writerow(["update","training_loss","common_one_step_nmse","world_ids","trajectories","starts"])
        for step in range(1,updates+1):
            idx=rand.integers(len(ids),size=batch_size)
            offsets=rand.integers(x.shape[1]-WINDOW+1,size=batch_size)
            times=offsets[:,None]+np.arange(WINDOW)[None]
            X,Y=x[idx[:,None],times],y[idx[:,None],times]
            if method=="grbal":
                p=adapt_weights(model,private_weights(model,batch_size),X[:,:SUPPORT],Y[:,:SUPPORT],inner_lr,True)
                loss=(model(X[:,SUPPORT:],p)-Y[:,SUPPORT:]).square().mean()
                with torch.no_grad():
                    common=(model(X)-Y).square().mean()
            else:
                loss=(model(X)-Y).square().mean()
                common=loss.detach()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            log.writerow([step,loss.item(),common.item()," ".join(map(str,ids[idx])),
                          " ".join(map(str,idx))," ".join(map(str,offsets))])
            if step in checkpoints:
                f.flush()
                error,by_world=validate(pred,val,tip_fn)
                if not np.isfinite(error):
                    raise FloatingPointError("Nonfinite validation result")
                path=folder/f"step{step}.pt"
                payload=dict(model=model.state_dict(),scale=scale.values,arch=arch,method=method,
                             joints=j,inner_lr=inner_lr,outer_lr=outer_lr,batch_size=batch_size,
                             seed=int(seed),step=step,validation_cm=error)
                torch.save(payload,path.with_suffix(".part"))
                os.replace(path.with_suffix(".part"),path)
                metric=dict(update=step,validation_cm=error,by_world_cm=by_world)
                if known is not None:
                    metric["known_cm"],metric["known_by_world_cm"]=validate(pred,known,tip_fn)
                metrics.append(metric)
                if error<best:
                    best,selected=error,path
    save_json(folder/"validation.json",metrics)
    save_json(folder/"selection.json",dict(checkpoint=selected.name,validation_cm=best,
              updates=updates,presented_transitions=updates*batch_size*WINDOW,
              parameters=sum(p.numel() for p in model.parameters()),
              elapsed_seconds=time.perf_counter()-start_time))
    return load_predictor(selected)


def load_predictor(path):
    path=Path(path)
    if path.is_dir():
        path=path/json.loads((path/"selection.json").read_text())["checkpoint"]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    torch.set_num_threads(1)
    model=Dynamics(ck["joints"],ck["arch"])
    model.load_state_dict(ck["model"],strict=True)
    model.eval()
    return Predictor(model,Scale(ck["scale"]),ck["inner_lr"])
