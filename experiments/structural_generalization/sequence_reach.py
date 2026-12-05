"""Simulate a fixed public library of precommitted torque sequences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"reach3d_transfer"))
import worlds

physics=worlds.physics
OUT=HERE/"timed_runs"/"sequence_3d"
LOCK=HERE/"sequence_lock.json"
PHASES={"development":202612041,"confirmation":202612042,"learned":202612043}
REPEATS=(6101,6202,6303,6404,6505,6606,6707,6808)
HORIZONS=(3,4,5,6)
SURROGATES=np.array([-.8,-.3,.3,.8])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_sources():
    paths=[HERE/name for name in ("sequence_protocol.md","sequence_reach.py","sequence_learned.py","prediction_models.py")]
    paths.extend([Path(worlds.__file__),Path(physics.__file__),HERE.parent/"reach3d_transfer"/"training.py",
                  HERE.parent/"reach3d_transfer"/"evaluation.py",HERE.parent/"spatial_shear"/"models.py"])
    return {p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}


def config(phase,repeat,block):
    n=4 if phase=="learned" else 8
    def rng(stream):return np.random.default_rng([PHASES[phase],repeat,stream])
    initial,rest,goal=worlds.bases(rng(1),n,phase!="development")
    strengths=rng(2)
    low,high=strengths.uniform(.20,.42,n)[block],strengths.uniform(.62,.88,n)[block]
    draws=rng(3).integers(2**30,size=(n,6))[block]
    return initial[block],rest[block],goal[block],np.array([-high,-low,low,high]),draws


def common_library(rest,goal,draws,nstep):
    # Libraries must be constructible from these three public inputs alone.
    a,b=np.meshgrid(SURROGATES,SURROGATES,indexing="ij")
    h,v=a.ravel(),b.ravel()
    state=np.broadcast_to(rest,(16,1,8))
    paths=np.empty((16,1,0,4))
    banks={}
    for k,seed in enumerate(draws[:nstep]):
        options=physics.candidates(state,goal,int(seed))
        nxt=physics.rollout(state[:,:,None],options,"inertia",h[:,None,None],v[:,None,None],physics.hand(rest))[...,-1,:]
        distances=np.linalg.norm(physics.hand(nxt)-goal,axis=-1)
        order=np.argsort(distances.reshape(16,-1),kind="stable")[:,:2]
        parent,action=np.divmod(order,32)
        row=np.arange(16)[:,None]
        paths=np.concatenate([paths[row,parent],options[row,parent,action][:,:,None]],axis=2)
        state=nxt[row,parent,action]
        banks[k+1]=paths.reshape(32,k+1,4)
    return banks


def rollout_sequence(rest,commands,h,v,full=False):
    state=rest
    traces=[]
    for k in range(commands.shape[-2]):
        path=physics.rollout(state,commands[...,k,:],"inertia",h,v,physics.hand(rest))
        state=path[...,-1,:]
        if full:traces.append(path)
    return np.concatenate(traces,axis=-2) if full else physics.hand(state)


def evaluate_bank(init,rest,goal,levels,draws,commands):
    hidx=np.repeat(np.arange(4),2)
    fam=np.tile([0,1],4)
    vidx=np.where(fam==0,hidx,3-hidx)
    probe=worlds.motor(init,worlds.X)
    possible=physics.rollout(init,probe,"inertia",levels,0.,physics.hand(init))
    observed=worlds.record(np.broadcast_to(init,(8,8)),np.broadcast_to(probe,(8,4)),levels[hidx],np.zeros(8))
    np.testing.assert_array_equal(observed[::2],observed[1::2])
    allowed=np.all(abs(observed[:,None,1:]-possible[None])<=1e-10,axis=(-1,-2))
    assert allowed[np.arange(8),hidx].all()
    pred=rollout_sequence(rest,commands[None,None],levels[:,None,None],levels[None,:,None])
    costs=1000*np.linalg.norm(pred-goal,axis=-1)
    expected=np.empty((2,8,3,32))
    for stage in range(2):
        for i in range(8):
            ii=np.arange(4) if stage==0 else np.flatnonzero(allowed[i])
            jj=ii if fam[i]==0 else 3-ii
            expected[stage,i,0]=costs[ii,jj].mean(0)
            expected[stage,i,1]=costs[ii].mean((0,1))
            expected[stage,i,2]=costs[hidx[i],vidx[i]]
    choice=expected.argmin(-1)
    executed=rollout_sequence(rest,commands[choice],levels[hidx][None,:,None],levels[vidx][None,:,None],full=True)
    endpoint=physics.hand(executed[...,-1,:])
    np.testing.assert_allclose(endpoint,pred[hidx[None,:,None],vidx[None,:,None],choice],rtol=0,atol=1e-12)
    miss=1000*np.linalg.norm(endpoint-goal,axis=-1)
    return dict(init=init,rest=rest,goal=goal,levels=levels,draws=draws,
                hidx=hidx,vidx=vidx,family=fam,probe=probe,observed=observed,allowed=allowed,
                commands=commands,possible_endpoints=pred,costs=expected,choice=choice,
                executed=executed,miss_mm=miss)


def folder(phase,repeat):
    return OUT/phase/f"r{repeat}"


def run_block(args):
    phase,repeat,block,horizons=args
    initial,rest,goal,levels,draws=config(phase,repeat,block)
    np.testing.assert_allclose(physics.hand(rest)-physics.hand(initial),.02*worlds.Z,atol=1e-9)
    np.testing.assert_allclose(goal-physics.hand(rest),.1*worlds.Z,atol=1e-9)
    banks=common_library(rest,goal,draws,max(horizons))
    for hor in horizons:
        result=evaluate_bank(initial,rest,goal,levels,draws,banks[hor])
        worlds.save(folder(phase,repeat)/f"block_{block}_h{hor}.npz",**result)


def summarize(paths):
    fam=[];scores=[];indices=[];hs=[]
    for path in paths:
        with np.load(path) as d:
            fam.extend(d["family"]);scores.append(d["miss_mm"]);indices.append(d["choice"]);hs.append(d["allowed"].sum(1))
    fam=np.array(fam);score=np.concatenate(scores,axis=1);choice=np.concatenate(indices,axis=1)
    groups={}
    for name,subset in (("both",np.ones(len(fam),bool)),("positive",fam==0),("negative",fam==1)):
        actual=score[:,subset];picks=choice[:,subset]
        groups[name]=dict(n=int(subset.sum()),mean_miss_mm=actual.mean(1).tolist(),
                          hits=(actual<=10).sum(1).tolist(),gain_mm=float((actual[1,:,1]-actual[1,:,0]).mean()),
                          different_commands=int((picks[1,:,0]!=picks[1,:,1]).sum()))
    checks={f"{k}_reachable":g["hits"][1][0]>=g["n"]/2 for k,g in groups.items() if k!="both"}
    checks.update({f"{k}_positive_gain":g["gain_mm"]>0 for k,g in groups.items() if k!="both"})
    checks["pooled_5mm"]=groups["both"]["gain_mm"]>=5
    return dict(groups=groups,checks=checks,passed=bool(all(checks.values())),unique_cue=int((np.concatenate(hs)==1).sum()))


def gate(phase,workers):
    assert json.loads(LOCK.read_text())==lock_sources()
    if phase=="development":
        horizons=HORIZONS
    else:
        dev=json.loads((HERE/"sequence_development.json").read_text())
        assert dev["selected"] and dev["lock_sha256"]==digest(LOCK)
        horizons=[dev["selected"]]
    dest=folder(phase,0)
    dest.mkdir(parents=True,exist_ok=False)
    try:
        jobs=[(phase,0,j,horizons) for j in range(8)]
        with ProcessPoolExecutor(max_workers=workers) as executor:list(executor.map(run_block,jobs))
        scores={h:summarize(sorted(dest.glob(f"*_h{h}.npz"))) for h in horizons}
        result=dict(phase=phase,controllers=["aware","independent","exact"],stages=["before","after"],
                    lock_sha256=digest(LOCK),horizons=scores,
                    selected=next((h for h in horizons if scores[h]["passed"]),None),
                    records={p.name:digest(p) for p in sorted(dest.glob("*.npz"))})
        (HERE/f"sequence_{phase}.json").write_text(json.dumps(result,indent=2)+"\n")
        print(phase,result["selected"],[(h,g["groups"]["both"]["gain_mm"],g["groups"]["positive"]["hits"][1][0],
                            g["groups"]["negative"]["hits"][1][0]) for h,g in scores.items()])
    except Exception:
        (dest/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=("lock","development","confirmation"))
    arg.add_argument("--workers",type=int,default=4)
    opts=arg.parse_args()
    if opts.stage=="lock":
        with LOCK.open("x") as out:json.dump(lock_sources(),out,indent=2)
    else:gate(opts.stage,opts.workers)
