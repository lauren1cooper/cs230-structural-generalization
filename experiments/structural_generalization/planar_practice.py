"""Score four original planar learners on the complete committed-then-feedback reach."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import torch
from scipy.stats import t
import planar_sequence as design

HERE=design.HERE
spec=importlib.util.spec_from_file_location("planar_holding",HERE.parent/"action_map_planner"/"evaluate.py")
planner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)
import study_data as sd
from learner import load_model
from models import tensor

REPEATS=(101,202,303,404,505)
MODELS=("graph_supervised","map_supervised","graph_grbal","map_grbal")
HISTORIES=("direct","reverse","independent")
ROOT=design.ROOT/"evaluation"
CHECKPOINTS=HERE.parent/"interception_transfer"/"runs"/"reliability"/"runs"
LOCK=HERE/"planar_practice_lock.json"
STAGES=12


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def signatures():
    files=[Path(__file__),LOCK.with_name("planar_practice_protocol.md"),design.LOCK,
           HERE/"planar_sequence_confirmation.json",Path(planner.__file__),Path(sd.__file__)]
    files.extend(Path(sys.modules[k].__file__) for k in ("evaluate_map","learner","models","compare"))
    return {p.relative_to(HERE.parent).as_posix():sha(p) for p in files}


def selected_horizon():
    result=json.loads((HERE/"planar_sequence_confirmation.json").read_text())
    h=result["first_passing_horizon"]
    assert h is not None and result["horizons"][str(h)]["passed"]
    return h


def prepare(seed):
    """Prepare disjoint evaluator-only truth and common actor inputs, once per repeat."""
    h=selected_horizon()
    assert signatures()==json.loads(LOCK.read_text())["sources"]
    folder=ROOT/f"r{seed}"
    folder.mkdir(exist_ok=False)
    rows=[]
    for b in range(4):
        block=REPEATS.index(seed)*4+b
        design.simulate_block(("evaluation",block,(h,)))
        with np.load(ROOT/f"block_{block}.npz") as d:
            for i,x in enumerate(d["levels"]):
                for rule in (0,1):
                    vi=i if rule==0 else 3-i
                    initial=d["initial"]
                    rest=d["rest"]
                    support=np.concatenate([sd.observe(initial[None]),d["observations"][i]])
                    standard=sd.fixed_query(rest,d["goal"])
                    world=sd.world("inertia",x,d["levels"][vi],initial)
                    fixed_truth=sd.tip(world.move(rest,standard[None])[0,-1,1:4])
                    rows.append(dict(init=initial,rest=rest,goal=d["goal"],rule=rule,x=x,y=d["levels"][vi],block=block,
                                     standard=standard,standard_truth=fixed_truth,trace=support,probe=np.repeat(d["probe"],8,axis=0),
                                     bank=d[f"commands_{h}"],angles=d["angles"],amps=d["amps"],
                                     sequence_truth=sd.tip(d[f"states_{h}"][i,vi,:,1:4])))
    p={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    p["angles"],p["amps"]=planner.extended_draws(p,seed)
    for k in ("trace","probe","bank","rest","goal","standard","angles","amps"):
        np.testing.assert_array_equal(p[k][::2],p[k][1::2])
    for hname in HISTORIES:
        with np.load(CHECKPOINTS/f"r{seed}"/f"{hname}_train.npz") as ds:
            assert not np.intersect1d(p["x"],ds["xs"]).size
    np.savez_compressed(folder/"panel.npz",**p)


@torch.no_grad()
def predict_bank(model,weights,cue,state,bank):
    s=tensor(state)[:,None,:].expand(-1,bank.shape[1],-1)
    commands=tensor(bank)
    for k in range(bank.shape[2]):
        u=commands[:,:,k]
        for _ in range(8):
            x=model.scale.inputs(s,u)
            s=s+model.scale.increment(model.predict(x,weights,cue))
    if not torch.isfinite(s).all():
        raise FloatingPointError("Nonfinite committed-sequence forecast")
    return sd.tip(s[:,:,:3].numpy())


def run_fit(job):
    seed,model_name,history=job
    lock=json.loads(LOCK.read_text())
    assert lock["sources"]==signatures()
    torch.set_num_threads(1)
    folder=ROOT/f"r{seed}"
    target=folder/f"{history}_{model_name}.npz"
    ck=CHECKPOINTS/f"r{seed}"/f"{history}_{model_name}"/"step2400.pt"
    signature=[sha(LOCK),sha(folder/"panel.npz"),sha(ck)]
    assert signature[-1]==lock["checkpoints"][f"{seed}/{history}_{model_name}"]
    if target.exists():
        with np.load(target) as archived:
            np.testing.assert_array_equal(archived["signature"],signature)
        return
    with np.load(folder/"panel.npz") as saved:
        rules=saved["rule"]
        idx=np.arange(len(rules)) if history=="independent" else np.flatnonzero(rules==HISTORIES.index(history))
        p={k:saved[k][idx] for k in saved.files}
    n=len(idx); h=p["bank"].shape[2]; ids=np.arange(n)
    worlds=[sd.world("inertia",x,y,s) for x,y,s in zip(p["x"],p["y"],p["init"])]
    model=load_model(ck)
    weights=tuple(w.detach() for w in model.initial(n))
    cue=model.evidence(p["trace"],p["probe"])
    trace=p["trace"];motors=p["probe"]
    standard=np.empty((STAGES,n,2))
    predicted=np.empty((STAGES,n,32,2))
    chosen=np.empty((STAGES,n),np.uint8)
    poses=np.empty((STAGES,n,126,11))
    commands=np.empty((STAGES,n,125,3))
    picks=np.full((STAGES,n,125),255,np.uint8)
    contact=np.empty((STAGES,n,125),np.uint8)
    for stage in range(STAGES):
        if stage==1:
            weights=planner.adapt(model,weights,p["trace"],p["probe"],.01)
        elif stage>=2:
            weights=planner.adapt(model,weights,trace,motors,.001,evidence=cue)
        context=cue if stage else None
        state=p["rest"].copy();poses[stage,:,0]=state
        standard[stage]=planner.forecasts(model,weights,context,sd.observe(state),p["standard"][:,None])[:,0]
        predicted[stage]=predict_bank(model,weights,context,sd.observe(state),p["bank"])
        chosen[stage]=np.linalg.norm(predicted[stage]-p["goal"][:,None],axis=-1).argmin(-1)
        committed=p["bank"][ids,chosen[stage]]
        for k in range(125):
            if k<h:
                cmd=committed[:,k]
            else:
                opts=sd.options(state,p["goal"],p["angles"][:,k],p["amps"][:,k])
                _,distance,hits=planner.candidate_scores(model,weights,context,sd.observe(state),opts,p["goal"],"occupancy",125-k)
                choice=planner.select(hits,distance)
                cmd=opts[ids,choice];picks[stage,:,k]=choice
            trajectory=sd.moves(worlds,state,cmd)
            if k==0:
                trace=sd.observe(np.concatenate((state[:,None],trajectory),axis=1))
                motors=np.repeat(cmd[:,None],8,axis=1)
            hand=sd.tip(trajectory[:,:,1:4])
            contact[stage,:,k]=np.packbits(np.linalg.norm(hand-p["goal"][:,None],axis=-1)<=.01,axis=1)[:,0]
            state=trajectory[:,-1]
            commands[stage,:,k]=cmd;poses[stage,:,k+1]=state
        np.testing.assert_allclose(sd.tip(poses[stage,:,h,1:4]),p["sequence_truth"][ids,chosen[stage]],atol=1e-11,rtol=0)
    a=1000*np.linalg.norm(standard-p["standard_truth"],axis=-1)
    b=1000*np.linalg.norm(sd.tip(poses[:,:,h,1:4])-p["goal"],axis=-1)
    c=np.unpackbits(contact,axis=-1).sum(-1)/10
    temp=target.with_suffix(".partial")
    with temp.open("xb") as f:
        np.savez_compressed(f,idx=idx,A=a,B=b,C=c,standard=standard,bank_prediction=predicted,chosen=chosen,
                            state=poses,commands=commands,picks=picks,contacts=contact,signature=signature)
    temp.replace(target)
    print("Completed",seed,history,model_name,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","panels","fits"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="lock":
        assert not LOCK.exists() and not ROOT.exists()
        checkpoints={}
        for seed in REPEATS:
            for history in HISTORIES:
                for m in MODELS:
                    ck=CHECKPOINTS/f"r{seed}"/f"{history}_{m}"/"step2400.pt"
                    checkpoints[f"{seed}/{history}_{m}"]=sha(ck)
        LOCK.write_text(json.dumps(dict(sources=signatures(),checkpoints=checkpoints),indent=2))
        return
    if args.stage=="panels":
        ROOT.mkdir(exist_ok=False)
        jobs=REPEATS
        func=prepare
    else:
        jobs=[(s,m,h) for s in REPEATS for m in MODELS for h in HISTORIES]
        func=run_fit
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(func,j) for j in jobs]
        for future in as_completed(futures): future.result()


if __name__=="__main__":
    main()
