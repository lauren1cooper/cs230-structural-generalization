"""Reaches directly toward each goal and updates only on completed motor commands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import physics
from learner import load_predictor
from fit import fit_folder, digest, write_npz

HERE = Path(__file__).resolve().parent
TRIALS, DECISIONS, SAMPLES, OPTIONS = 50, 125, 8, 32
KINDS=("occupancy","endpoint")

def panel(seed):
    rng=np.random.default_rng([9184236,seed])
    magnitudes=np.array([rng.uniform(.20,.42),rng.uniform(.62,.88)])
    levels=np.r_[-magnitudes[::-1],magnitudes]
    pos,corner,level,fam=np.indices((2,4,4,2)).reshape(4,-1)
    q=physics.initial_state(physics.POSTURES[pos+2])
    goal=physics.goals(q)[np.arange(len(q)),corner]
    h=levels[level]
    return dict(start=q,goal=goal,anchor=physics.hand(q),h=h,v=np.where(fam==0,h,-h),
                posture=pos+2,corner=corner,family=fam,
                pool_seeds=rng.integers(2**30,size=DECISIONS),probe_seed=int(rng.integers(2**30)))

def forecast(ctx,s,actions,coast=False):
    seq=np.repeat(actions[:,:,None],SAMPLES,axis=2)
    if coast:
        seq=np.concatenate((seq,np.zeros_like(seq)),axis=2)
    return physics.hand(ctx.rollout(s,seq))

def fixed_queries(world,mech):
    start=world["start"]; commands=physics.candidates(start,world["goal"],int(world["probe_seed"]),OPTIONS)[:,1:]
    physical=physics.rollout(start[:,None],commands,mech,world["h"][:,None],world["v"][:,None],world["anchor"][:,None])
    return commands,physics.hand(physical[:,:,-1])

def query_score(ctx,world,commands,truth):
    predicted=forecast(ctx,world["start"],commands)[:,:,-1]
    return np.linalg.norm(predicted-truth,axis=-1).mean(1)*1000,predicted[:,0]

def evaluate(folder,seed,mech,planner,online):
    weights=folder/"step2400.pt"
    name=planner+("_adapt" if online else "_frozen")
    output=folder/(name+".npz")
    check=json.dumps(dict(fit=digest(weights),evaluate=digest(__file__),physics=digest(physics.__file__),
                          seed=seed,mechanism=mech,planner=planner,online=online),sort_keys=True)
    if output.is_file():
        with np.load(output) as f:
            if str(f["signature"])!=check: raise ValueError(f"Invalid signature in {output}")
        return
    w=panel(seed)
    q,goal,anchor,h,v=(w[k] for k in ("start","goal","anchor","h","v"))
    n=len(q); ids=np.arange(n)
    # Frozen weights, memory, starting state, and per-decision innovations are
    # identical across repetitions. A single trace is their exact common result.
    trials=TRIALS if online else 1
    states=np.empty((trials,n,DECISIONS+1,8),np.float64)
    controls=np.empty((trials,n,DECISIONS,4),np.float64)
    choices=np.empty((trials,n,DECISIONS),np.uint8)
    distance=np.empty((trials,n,DECISIONS*SAMPLES),np.float32)
    contacts=np.empty((trials,n,DECISIONS),np.uint8)
    paths=np.empty((min(trials,5),n,DECISIONS*SAMPLES+1,3),np.float32)
    scores=np.empty((trials,n),np.float32)
    signed=np.empty((trials,n,3),np.float32)
    within=np.empty((11,n),np.float32)
    ctx=load_predictor(weights).initial(n)
    queries,truth=fixed_queries(w,mech)
    begun=time.perf_counter()
    for t in range(trials):
        points=q.copy()
        states[t,:,0]=points
        if t<len(paths): paths[t,:,0]=anchor
        scores[t],signed[t]=query_score(ctx,w,queries,truth)
        if t==0: within[0]=scores[0]
        for k in range(DECISIONS):
            options=physics.candidates(points,goal,int(w["pool_seeds"][k]),OPTIONS)
            pred=forecast(ctx,points,options,planner=="occupancy" and k+1<DECISIONS)
            d=np.linalg.norm(pred-goal[:,None,None],axis=-1)
            end=d[:,:,SAMPLES-1]
            if planner=="occupancy":
                hits=(d<=physics.RADIUS).sum(axis=2)
                rank=np.where(hits==hits.max(axis=1,keepdims=True),end,np.inf)
            else: rank=end
            idx=np.argmin(rank,axis=1)
            command=options[ids,idx]
            observed=physics.rollout(points,command,mech,h,v,anchor,steps=SAMPLES)
            xyz=physics.hand(observed)
            dist=np.linalg.norm(xyz-goal[:,None],axis=-1)
            start=k*SAMPLES
            distance[t,:,start:start+SAMPLES]=1000*dist
            contacts[t,:,k]=np.packbits(dist<=physics.RADIUS,axis=1)[:,0]
            if t<len(paths): paths[t,:,1+start:1+start+SAMPLES]=xyz
            choices[t,:,k]=idx
            controls[t,:,k]=command
            states[t,:,k+1]=observed[:,-1]
            if online:
                ctx=ctx.update(np.concatenate((points[:,None],observed),axis=1),
                               np.repeat(command[:,None],SAMPLES,axis=1))
            points=observed[:,-1]
            if t==0 and k<10: within[k+1]=query_score(ctx,w,queries,truth)[0]
        if (t+1)%10==0: print(folder.name,name,"completed trial",t+1,flush=True)
    write_npz(output,signature=check,states=states,controls=controls,choices=choices,distance_mm=distance,
              contacts=contacts,paths=paths,start_query_mm=scores,start_nominal_forecast=signed,
              first_ten_window_query_mm=within,fixed_actions=queries,fixed_truth=truth,
              represents_trials=TRIALS,elapsed_s=time.perf_counter()-begun,**w)
    print("Saved",output,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["history","arch","method","planner","mode"]:
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    if args.planner not in KINDS or args.mode not in ("adapt","frozen"):
        parser.error("Unknown planning or adaptation setting")
    gate=HERE/"runs"/"validation_gate.json"
    if not gate.is_file() or not json.loads(gate.read_text())["qualified"]:
        raise RuntimeError("The model competence check must pass before test scoring.")
    chosen=json.loads((HERE/"screen/summary.json").read_text())["selected"]
    if chosen not in physics.LAWS: raise ValueError("No physics mechanism qualified.")
    torch.set_num_threads(1)
    evaluate(fit_folder(HERE,args.seed,args.history,args.arch,args.method),args.seed,chosen,args.planner,args.mode=="adapt")
