"""Fit the locked learned dynamics models and score their first physical reaches."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "spatial_shear"))
from models import Dynamics, Predictor, Scale, adapt_weights, load_predictor, private_weights, tensor

RUNS = ROOT/"runs"
REPEATS = (101,202,303,404,505)
BUDGETS = (8,32,128,256)
SOURCES = ("together","opposite","shuffled")
ARCHES = ("mlp","graph")
METHODS = ("supervised","grbal")
CONTEXTS = ("before","correct")
UPDATES = 2400
INNER = .01


def tip(states):
    angles=np.cumsum(np.asarray(states)[..., :3],axis=-1)
    return .12*np.stack([np.cos(angles).sum(axis=-1),np.sin(angles).sum(axis=-1)],axis=-1)


def inputs(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {key:z[key] for key in keys}


def split_observations(data, scale, movement, command):
    s,a=tensor(data[movement]),tensor(data[command])
    assert s.shape==(len(a),9,6) and a.shape==(len(s),8,3)
    return scale.inputs(s[:,:-1],a),scale.targets(s)


def diagnostic(predictor, data):
    errors=[]
    for i in range(0,len(data["lower"]),32):
        ix=slice(i,i+32)
        context=predictor.adapt(data["lower"][ix],data["probe"][ix])
        predicted=context.rollout(data["upper"][ix,0],data["query"][ix,None])[:,0,-1]
        errors.extend(np.linalg.norm(tip(predicted)-tip(data["upper"][ix,-1]),axis=1))
    return float(100*np.mean(errors))


def train(folder, data, val, rep, arch, method):
    torch.manual_seed(700000+rep)
    rng=np.random.default_rng(800000+rep)
    model=Dynamics(3,arch)
    scale=Scale.fit(np.concatenate((data["lower"],data["upper"])),np.concatenate((data["probe"],data["query"])))
    lx,ly=split_observations(data,scale,"lower","probe")
    ux,uy=split_observations(data,scale,"upper","query")
    assert len(lx)==len(ux)==1024
    learner=Predictor(model,scale,INNER)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    started=time.perf_counter()
    # Fixed subsample for checkpoint diagnostics with fresh validation recordings.
    known_indices=np.random.default_rng(930000+rep).choice(len(lx),size=64,replace=False)
    known={key:array[known_indices] for key,array in data.items()}
    with (folder/"history.tmp").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["update","loss","one_step_nmse","familiar_cm","validation_cm","episodes"])
        for step in range(1,UPDATES+1):
            ids=rng.integers(len(lx),size=8)
            if method=="grbal":
                params=adapt_weights(model,private_weights(model,len(ids)),lx[ids],ly[ids],INNER,True)
                loss=(model(ux[ids],params)-uy[ids]).square().mean()
                with torch.no_grad():
                    common=.5*((model(lx[ids])-ly[ids]).square().mean()+(model(ux[ids])-uy[ids]).square().mean())
            else:
                x=torch.cat([lx[ids],ux[ids]],dim=1)
                y=torch.cat([ly[ids],uy[ids]],dim=1)
                loss=(model(x)-y).square().mean()
                common=loss.detach()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {folder}, update {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            familiar=valid=""
            if step%400==0:
                familiar=diagnostic(learner,known)
                valid=diagnostic(learner,val)
            writer.writerow([step,float(loss.detach()),float(common),familiar,valid," ".join(map(str,ids))])
    payload=dict(joints=3,arch=arch,method=method,inner_lr=INNER,outer_lr=.001,step=UPDATES,seed=700000+rep,
                 scale=scale.values,model=model.state_dict(),elapsed_s=time.perf_counter()-started)
    torch.save(payload,folder/"weights.tmp")
    os.replace(folder/"history.tmp",folder/"history.csv")
    os.replace(folder/"weights.tmp",folder/"selected.pt")


def score(folder, data):
    predictor=load_predictor(folder/"selected.pt")
    fields=["case","block","x_id","y_id","family","region","X","Y","context",
            "prediction_cm","reach_cm","axial_mm","force_N","choice","hit"]
    xy_by_context={}
    with (folder/"scores.tmp").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(fields)
        for context in CONTEXTS:
            endpoints=[]
            for i in range(0,len(data["initial"]),8):
                ix=slice(i,i+8)
                lower,probe=data["lower"][ix],data["probe"][ix]
                if context=="before":
                    lower,probe=lower[:,:1],probe[:,:0]
                updated=predictor.adapt(lower,probe)
                state=updated.rollout(data["initial"][ix],data["pool"][ix])[:,:,-1]
                endpoints.append(tip(state))
            xy=np.concatenate(endpoints)
            if xy.shape!=data["truth"].shape or not np.isfinite(xy).all():
                raise ValueError(f"Invalid forecast for {folder}")
            xy_by_context[context]=xy
            choice=np.linalg.norm(xy-data["goal"][:,None,:],axis=-1).argmin(axis=1)
            ii=np.arange(len(choice))
            offset=data["truth"][ii,choice]-data["goal"]
            distances=100*np.linalg.norm(offset,axis=1)
            error=100*np.linalg.norm(xy[:,1:]-data["truth"][:,1:],axis=-1).mean(axis=1)
            for i in ii:
                writer.writerow([i,*[data[k][i] for k in fields[1:8]],context,error[i],distances[i],
                                 1000*offset[i,1],data["forces"][i,choice[i],1],choice[i],int(distances[i]<=1.)])
    np.savez_compressed(folder/"predictions.tmp.npz",**xy_by_context)
    os.replace(folder/"predictions.tmp.npz",folder/"predictions.npz")
    os.replace(folder/"scores.tmp",folder/"scores.csv")


def work(spec, stage):
    rep,budget,source,arch,method=spec
    base=RUNS/f"r{rep}"
    folder=base/f"n{budget}"/f"{arch}_{method}_{source}"
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    training_keys=("lower","probe","upper","query")
    if stage in ("all","fit") and not (folder/"selected.pt").exists():
        data=inputs(base/f"n{budget}"/f"{source}.npz",training_keys)
        val=inputs(base/f"validation_{source}.npz",training_keys)
        train(folder,data,val,rep,arch,method)
    if stage in ("all","test") and not (folder/"scores.csv").exists():
        test=inputs(base/"test.npz",("lower","probe","initial","pool","truth","goal","forces","block","x_id","y_id","family","region","X","Y"))
        score(folder,test)
    return str(folder.relative_to(RUNS))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--stage",choices=("fit","test","all"),default="all")
    args=parser.parse_args()
    specs=list(itertools.product(REPEATS,BUDGETS,SOURCES,ARCHES,METHODS))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs=[workers.submit(work, spec, args.stage) for spec in specs]
        for count,task in enumerate(as_completed(jobs),1):
            print(count,"/",len(jobs),task.result(),flush=True)


if __name__=="__main__":
    main()
