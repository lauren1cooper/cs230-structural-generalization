"""Planar scalar response and graph objective applied to the four 3D joint axes."""
import csv
import hashlib
import json
import time
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
import os

from worlds import HERE, SEEDS, HISTORIES, MODELS, physics
sys.path.insert(0,str(HERE.parents[1]))
from experiments.spatial_shear.models import Scale, Dynamics, tensor, private_weights
import numpy as np
import torch
from torch import nn


def sha(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def folder_for(seed,history,arch,method):
    return HERE/"runs"/f"r{seed}"/f"{history}_{arch}_{method}"


def design(states,actions):
    q = states[:,0,:4]
    return np.column_stack((np.ones(len(q)),np.sin(q),np.cos(q),actions[:,0]))


def displacement(states):
    return (physics.hand(states[:,-1])-physics.hand(states[:,0]))[:,0]


class Model:
    def __init__(self,scale,calibration=None):
        self.graph = Dynamics(4,"graph")
        self.scale = scale
        self.calibration = calibration
        self.response = None
        if calibration is not None:
            self.response = nn.Linear(12,8)
            nn.init.zeros_(self.response.weight)
            nn.init.zeros_(self.response.bias)

    def evidence(self,states,actions):
        if self.response is None:
            return None
        c=self.calibration
        return tensor((displacement(states)-design(states,actions)@c["coef"])/c["sd"])

    def predict(self,x,params,cue):
        pred=self.graph(x,params)
        if self.response is not None and cue is not None:
            pred=pred+self.response(x)*cue.reshape((-1,)+(1,)*(x.ndim-1))
        return pred

    def update(self,params,inputs,targets,cue,rate,meta=False):
        loss=(self.predict(inputs,params,cue)-targets).square().mean(dim=(1,2)).sum()
        grad=torch.autograd.grad(loss,params,create_graph=meta)
        return tuple(p-rate*g for p,g in zip(params,grad))


def load_model(checkpoint):
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=Model(Scale(ck["scale"]),ck["calibration"])
    model.graph.load_state_dict(ck["graph"])
    if model.response is not None:
        model.response.load_state_dict(ck["response"])
    return model


def read(path):
    with np.load(path) as f:
        return {k:f[k] for k in f.files}


def prepared(model,d):
    out=[]
    for sk,ak in (("lower","probe"),("upper","query")):
        s=tensor(d[sk]); u=tensor(d[ak])
        out.extend((model.scale.inputs(s[:,:-1],u),model.scale.targets(s)))
    return (*out,model.evidence(d["lower"],d["probe"]))


def losses(model,batch,rows,meta):
    a,y,b,z=(v[rows] for v in batch[:4])
    cue=None if batch[4] is None else batch[4][rows]
    w=private_weights(model.graph,len(a))
    wp=model.update(w,a,y,None,.01,meta)
    return ((model.predict(a,w,None)-y).square().mean(),
            (model.predict(b,w,cue)-z).square().mean(),
            (model.predict(b,wp,cue)-z).square().mean())


def train(job):
    seed,history,arch,method=job
    folder=folder_for(*job)
    folder.mkdir(exist_ok=True,parents=True)
    sources=[folder.parent/f"{history}_{split}.npz" for split in ("train","val")]
    signature=[sha(p) for p in [__file__,*sources,HERE/"screen.json"]]
    final=folder/"step2400.pt"
    if final.exists():
        assert torch.load(final,weights_only=True)["signature"]==signature
        return
    torch.set_num_threads(1)
    torch.manual_seed(700000+seed)
    rng=np.random.default_rng(800000+seed)
    d,val=map(read,sources)
    scale=Scale.fit(np.concatenate([d["lower"],d["upper"]]),np.concatenate([d["probe"],d["query"]]))
    cal=None
    if arch=="map":
        X=design(d["lower"],d["probe"]); y=displacement(d["lower"])
        c=np.linalg.lstsq(X,y,rcond=1e-8)[0]
        cal=dict(coef=c.tolist(),sd=max(float((y-X@c).std()),1e-6))
    model=Model(scale,cal)
    trainbatch,valid=prepared(model,d),prepared(model,val)
    params=list(model.graph.parameters())+([] if model.response is None else list(model.response.parameters()))
    opt=torch.optim.Adam(params,lr=.001)
    start=time.perf_counter()
    with (folder/"history.tmp").open("w",newline="") as h,(folder/"validation.tmp").open("w",newline="") as v:
        history_log=csv.writer(h); val_log=csv.writer(v)
        history_log.writerow(["update","objective_nmse","query_theta_nmse","query_prime_nmse","episodes"])
        val_log.writerow(["update","query_theta_nmse","query_prime_nmse","query_no_evidence_nmse"])
        for step in range(2401):
            if step:
                rows=rng.integers(len(d["lower"]),size=8)
                support,before,after=losses(model,trainbatch,rows,method=="grbal")
                loss=after if method=="grbal" else .5*(support+before)
                if not torch.isfinite(loss): raise FloatingPointError((job,step))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                history_log.writerow([step,loss.item(),before.item(),after.item()," ".join(map(str,rows))])
            if step%400==0:
                _,before,after=losses(model,valid,slice(None),False)
                no_cue=(model.predict(valid[2],None,None)-valid[3]).square().mean()
                scores=[before.item(),after.item(),no_cue.item()]
                if not np.isfinite(scores).all(): raise FloatingPointError((job,step,scores))
                val_log.writerow([step,*scores])
    for name in ("history","validation"):
        (folder/f"{name}.tmp").replace(folder/f"{name}.csv")
    tmp=folder/"checkpoint.tmp"
    torch.save(dict(graph=model.graph.state_dict(),response=None if model.response is None else model.response.state_dict(),
                    calibration=cal,scale=scale.values,elapsed_s=time.perf_counter()-start,signature=signature,
                    repeat=seed,history=history,arch=arch,method=method,update=2400),tmp)
    tmp.replace(final)
    print("Trained",*job,flush=True)


def grid(worker):
    jobs=[(s,h,a,m) for s,h,(a,m) in product(SEEDS,HISTORIES,MODELS)]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        list(pool.map(worker,jobs))


if __name__=="__main__":
    grid(train)

