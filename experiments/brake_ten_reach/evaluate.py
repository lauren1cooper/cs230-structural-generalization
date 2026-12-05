"""Evaluate the existing models over eight consecutive decisions toward one goal."""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

for flag in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[flag]="1"
import mujoco
from mujoco import rollout
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
EXPERIMENTS=ROOT.parent
sys.path.insert(0,str(EXPERIMENTS/"spatial_shear"))
from models import load_predictor
sys.path.insert(0,str(EXPERIMENTS/"brake_transfer_screen"))
from physics import template, tip
from panel import pool_at, PUSHES

def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()

def choose(predicted,goals):
    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predicted endpoint")
    return np.linalg.norm(predicted-goals[:,None],axis=-1).argmin(1)

def forecast(context,measured,options):
    eight=np.repeat(options[:,:,None,:],8,axis=2)
    states=context.rollout(measured,eight)[:,:,-1]
    return tip(states).astype(np.float32)

def score(spec):
    rep,n,a,m,s=spec
    torch.set_num_threads(1)
    tag=f"{a}_{m}_{s}"
    folder=ROOT/"runs"/f"r{rep}"/f"n{n}"/tag
    folder.mkdir(parents=True,exist_ok=True)
    panel_path=ROOT/"runs"/f"r{rep}"/"test.npz"
    checkpoint=EXPERIMENTS/"brake_target_learning"/"runs"/f"r{rep}"/f"n{n}"/tag/"selected.pt"
    panel_sha,weight_sha=sha(panel_path),sha(checkpoint)
    manifest=folder/"manifest.json"
    if manifest.is_file():
        old=json.loads(manifest.read_text())
        if old["checkpoint_sha256"]!=weight_sha or old["panel_sha256"]!=panel_sha:
            raise ValueError("Attempted to reuse a result from different inputs")
        if all((folder/k).is_file() for k in ("records.npz","scores.csv")):return spec
    predictor=load_predictor(checkpoint)
    with np.load(panel_path,allow_pickle=False) as z:
        p={k:z[k] for k in ("block","x_id","y_id","family","region","X","Y","lower","probe","release","goal","pool","forces","truth","pool_angles","pool_amps")}
    ids=np.flatnonzero(p["family"]=="independent")
    phys=p["block"]*16+p["x_id"]*4+p["y_id"]
    np.testing.assert_array_equal(phys[ids],np.arange(384))
    probe_rows=ids[::4]
    goal=p["goal"][ids]
    state=np.empty((2,384,PUSHES+1,11))
    commands=np.empty((2,384,PUSHES,3))
    choices=np.empty((2,384,PUSHES),np.int16)
    expected=np.empty((2,384,PUSHES,2),np.float32)
    first_pred=np.empty((2,96,128,2),np.float32)
    later_pred=np.empty((2,384,PUSHES-1,128,2),np.float32)
    local=np.arange(16)
    model_list=[copy.copy(template(False)) for _ in local]
    gear=model_list[0].actuator_gear[:,0].copy()
    data=mujoco.MjData(model_list[0])
    for ci,ctx in enumerate(("before","correct")):
        lower,probe=p["lower"][probe_rows],p["probe"][probe_rows]
        context=predictor.adapt(lower if ci else lower[:,:1],probe if ci else probe[:,:0])
        state[ci,:,0]=p["release"][ids]
        for block in range(24):
            rows=slice(block*16,block*16+16)
            mem_ids=block*4+np.arange(4)
            memory=context.select(mem_ids)
            expanded=context.select(np.repeat(mem_ids,4))
            for j,sim in enumerate(model_list):
                k=ids[block*16+j]
                sim.dof_damping[3:5]=[p["X"][k],p["Y"][k]]
            for decision in range(PUSHES):
                live=state[ci,rows,decision]
                measured=live[:,[1,2,3,6,7,8]]
                if not decision:
                    commands4=p["pool"][probe_rows[mem_ids],:,0]
                    pred4=forecast(memory,measured[::4],commands4)
                    first_pred[ci,mem_ids]=pred4
                    pred=np.repeat(pred4,4,axis=0)
                    options=np.repeat(commands4,4,axis=0)
                else:
                    options,_=pool_at(measured[:,:3],goal[rows],p["pool_angles"][block,decision],p["pool_amps"][block,decision],gear)
                    pred=forecast(expanded,measured,options)
                    later_pred[ci,rows,decision-1]=pred
                pick=choose(pred,goal[rows])
                motor=options[local,pick]
                expected[ci,rows,decision]=pred[local,pick]
                commands[ci,rows,decision]=motor
                choices[ci,rows,decision]=pick
                controls=np.repeat(motor[:,None,:],80,axis=1)
                raw,_=rollout.rollout(model_list,data,initial_state=live,control=controls)
                state[ci,rows,decision+1]=raw[:,-1]
                np.testing.assert_allclose(raw[:,-1,0]-live[:,0],.16,atol=1e-11,rtol=0)
    offset=(tip(state[:,:,1:,1:4])-goal[None,:,None,:])*1000
    dist=np.linalg.norm(offset,axis=-1)
    if not np.isfinite(dist).all():raise ValueError("Invalid simulator reach")
    tmp=folder/"records.part.npz"
    np.savez_compressed(tmp,state=state,commands=commands,choice=choices,expected=expected,
                        first_pred=first_pred,later_pred=later_pred)
    os.replace(tmp,folder/"records.npz")
    flds=["case","block","x_id","y_id","family","region","X","Y","context","prediction_cm","reach_cm",
          "axial_mm","force_N","choice","hit",*[f"d{k+1}_mm" for k in range(PUSHES)]]
    with (folder/"scores.part.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(flds)
        for ci,ctx in enumerate(("before","correct")):
            pred_error=np.linalg.norm(first_pred[ci,phys//4,1:]-p["truth"][:,1:],axis=-1).mean(1)*100
            for i,k in enumerate(phys):
                pick=choices[ci,k,0]
                writer.writerow([i,*[p[f][i] for f in flds[1:8]],ctx,pred_error[i],dist[ci,k,-1]/10,
                                 offset[ci,k,-1,1],p["forces"][i,pick,1],pick,int(dist[ci,k,-1]<=10),*dist[ci,k]])
    os.replace(folder/"scores.part.csv",folder/"scores.csv")
    (folder/"manifest.tmp").write_text(json.dumps(dict(checkpoint_sha256=weight_sha,panel_sha256=panel_sha,
                      repeat=rep,worlds=n,model=tag,numpy=np.__version__,torch=torch.__version__,mujoco=mujoco.__version__)))
    os.replace(folder/"manifest.tmp",manifest)
    return spec

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    specs=list(itertools.product((101,202,303,404,505),(8,32,128,256),("mlp","graph"),
                                 ("supervised","grbal"),("together","opposite","shuffled")))
    with ProcessPoolExecutor(args.workers) as pool:
        tasks={pool.submit(score,spec):spec for spec in specs}
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i==1 or i%12==0:print(f"{i}/{len(specs)} models evaluated",flush=True)
