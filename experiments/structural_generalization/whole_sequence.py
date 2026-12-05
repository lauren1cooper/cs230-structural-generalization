"""Fit sequence-level and composed action forecasts on identical source episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import command_transition as prior
from command_transition import HERE, FAMILIES, assignment_function, digest, interval, np, physics, rollout_sequence, worlds
from prediction_models import EndpointMap,PostureCue,ridge
from sequence_reach import SURROGATES

ROOT=HERE/"prediction_runs"/"whole_sequence"
LOCK=HERE/"whole_sequence_lock.json"
PHASES={"development":(tuple(range(9101,9106)),27129101,27129102),
        "confirmation":(tuple(range(9201,9209)),27129103,27129104)}
MODELS=("composed","direct")


def hashes():
    files=[Path(__file__),HERE/"whole_sequence_protocol.md",HERE/"command_transition.py",HERE/"prediction_models.py",
           HERE/"sequence_reach.py",HERE/"prediction_confirm.py",HERE/"prediction_diagnosis.py",
           HERE.parent/"interception_transfer"/"reliability.py",Path(worlds.__file__),Path(physics.__file__)]
    return {p.relative_to(HERE.parent).as_posix():digest(p) for p in files}


def retained_path(rest,goal,grid,slot,draws):
    """Compute just the selected hypothetical load pair's exact public beam."""
    n=len(rest)
    state=rest[:,None].copy()
    paths=np.empty((n,1,0,4))
    ids=np.arange(n)[:,None]
    a,b=np.divmod(grid,4)
    for draw in draws:
        options=physics.candidates(state,goal[:,None],int(draw))
        nxt=physics.rollout(state[:,:,None],options,"inertia",SURROGATES[a,None,None],
                            SURROGATES[b,None,None],physics.hand(rest)[:,None,None])[...,-1,:]
        distance=np.linalg.norm(physics.hand(nxt)-goal[:,None,None],axis=-1)
        best=np.argsort(distance.reshape(n,-1),axis=1,kind="stable")[:,:2]
        parent,motor=np.divmod(best,32)
        paths=np.concatenate([paths[ids,parent],options[ids,parent,motor][:,:,None]],axis=2)
        state=nxt[ids,parent,motor]
    return paths[np.arange(n),slot]


def generate_source(phase,seed):
    rng=np.random.default_rng([PHASES[phase][1],seed])
    assignments=assignment_function()
    levels,xid,vid=assignments(seed,"train")
    initial,rest,goal=worlds.bases(rng,1024,False)
    x=levels[xid]
    probe=worlds.motor(initial,worlds.X)
    trace=worlds.record(initial,probe,x,np.zeros(1024))
    grid=rng.integers(16,size=1024)
    slot=rng.integers(2,size=1024)
    draws=rng.integers(2**30,size=(32,3))
    commands=[]
    for g in range(32):
        rows=slice(g*32,g*32+32)
        commands.append(retained_path(rest[rows],goal[rows],grid[rows],slot[rows],draws[g]))
    commands=np.concatenate(commands)
    # Compare the optimized generator against the literal 32-option library.
    for i in (0,1,511,1023):
        bank=prior.common_library(rest[i],goal[i],draws[i//32],3)[3]
        np.testing.assert_allclose(commands[i],bank[grid[i]*2+slot[i]],atol=1e-12,rtol=0)
    source=dict(initial=initial,rest=rest,goal=goal,x=x,levels=levels,xid=xid,
                probe=np.repeat(probe[:,None],8,axis=1),trace=trace,grid=grid,slot=slot,draws=draws,commands=commands)
    for h,key in zip(FAMILIES,("direct","reverse","independent")):
        y=levels[vid[key]]
        raw=rollout_sequence(rest,commands,x,y,full=True)
        source[h+"_ys"]=y
        source[h+"_states"]=np.concatenate([rest[:,None],raw],axis=1)
    return source


class SequenceBasis(EndpointMap):
    def __init__(self,direct):
        self.direct=direct

    def feature_motion(self,state,action):
        if not self.direct:
            return self.motion(state,action)
        parts=[self.motion(state,action[...,k,:]) for k in range(3)]
        return np.concatenate(parts,axis=-1)

    def features(self,state,action,cue):
        z=self.feature_motion(state,action)/self.motion_sd
        q=(state[...,:4]-self.center)/self.posture_sd
        interactions=(q[...,None]*z[...,None,:]).reshape(*z.shape[:-1],-1)
        return np.concatenate([z,interactions,z*cue[...,None]],axis=-1)

    def fit_sequence(self,states,actions,cue):
        if self.direct:
            start=states[:,0]
            target=physics.hand(states[:,-1])-physics.hand(start)
        else:
            start=states[:,[0,8,16]].reshape(-1,8)
            target=states[:,[8,16,24]].reshape(-1,8)-start
            actions=actions.reshape(-1,4)
            cue=np.repeat(cue,3)
        self.center=start[:,:4].mean(0)
        self.posture_sd=np.maximum(start[:,:4].std(0),.1)
        self.motion_sd=np.maximum(self.feature_motion(start,actions).std(0),.1)
        self.coef=ridge(self.features(start,actions,cue),target,1.)
        return self

    def forecast_sequence(self,start,commands,cue):
        state=np.broadcast_to(start[:,None],(*commands.shape[:2],8)).copy()
        c=np.broadcast_to(cue[:,None],commands.shape[:2])
        if self.direct:
            return physics.hand(state)+self.features(state,commands,c)@self.coef
        for k in range(3):
            state=state+self.features(state,commands[:,:,k],c)@self.coef
        return physics.hand(state)


def run(job):
    phase,seed=job
    assert json.loads(LOCK.read_text())==hashes()
    folder=ROOT/phase/f"r{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    source_file=folder/"source.npz"
    if not source_file.exists():
        source=generate_source(phase,seed)
        worlds.save(source_file,**source,lock_signature=digest(LOCK))
    with np.load(source_file) as src:
        assert str(src["lock_signature"])==digest(LOCK)
        source=dict(src)
    prior.PANEL_SEEDS[phase]=PHASES[phase][2]
    panel=prior.create_panel(phase,seed)
    assert not np.intersect1d(source["levels"],panel["x"]).size
    panel_file=folder/"panel.npz"
    if not panel_file.exists(): worlds.save(panel_file,**panel)
    else:
        with np.load(panel_file) as old:
            for k in panel: np.testing.assert_array_equal(panel[k],old[k])
    calibrator=PostureCue().fit(source["trace"],source["probe"])
    cue=calibrator.predict(source["trace"],source["probe"])
    observed=calibrator.predict(panel["trace"],panel["probe"])
    for h in FAMILIES:
        out=dict(cue=observed,cue_center=calibrator.center,cue_coef=calibrator.coef,cue_scale=calibrator.scale,
                 cue_neutral=calibrator.neutral,signature=[digest(LOCK),digest(source_file),digest(panel_file)])
        for model_name in MODELS:
            model=SequenceBasis(model_name=="direct").fit_sequence(source[h+"_states"],source["commands"],cue)
            predicted=np.stack([model.forecast_sequence(panel["rest"],panel["bank"],c) for c in (np.zeros_like(observed),observed)])
            assert np.isfinite(predicted).all()
            np.testing.assert_allclose(predicted[:,::2],predicted[:,1::2],atol=1e-12,rtol=0)
            chosen=np.linalg.norm(predicted-panel["goal"][:,None],axis=-1).argmin(-1)
            ii=np.arange(len(panel["x"]))
            torque=panel["bank"][ii,chosen]
            actual=rollout_sequence(panel["rest"],torque,panel["x"],panel["y"])
            np.testing.assert_allclose(actual,panel["truth"][ii,chosen],atol=1e-12,rtol=0)
            out.update({model_name+"_"+k:v for k,v in dict(coef=model.coef,center=model.center,posture_sd=model.posture_sd,
                       motion_sd=model.motion_sd,predicted=predicted,chosen=chosen,torque=torque,actual=actual).items()})
        worlds.save(folder/f"{h}.npz",**out)
    print("Finished",phase,seed,flush=True)


def summarize(phase):
    rows={}
    for seed in PHASES[phase][0]:
        folder=ROOT/phase/f"r{seed}"
        with np.load(folder/"panel.npz") as p:
            family=p["family"];goal=p["goal"];truth=p["truth"]
        for name in MODELS:
            measures={}
            for h in FAMILIES:
                with np.load(folder/f"{h}.npz") as d:
                    pred=d[name+"_predicted"];actual=d[name+"_actual"]
                    miss=np.linalg.norm(actual-goal,axis=-1)*1000
                    measures[h]={"hit_pct":100.*(miss<=10),"miss_mm":miss,"forecast_mm":np.linalg.norm(pred-truth,axis=-1).mean(-1)*1000}
            for k in measures["mixed"]:
                matching=np.where(family==0,measures["positive"][k],measures["negative"][k])
                independent=measures["mixed"][k]
                sign=1 if k!="hit_pct" else -1
                for f in ("both","positive","negative"):
                    mask=np.ones(len(family),bool) if f=="both" else family==FAMILIES.index(f)
                    before_m,after_m=matching[:,mask].mean(1)
                    before_i,after_i=independent[:,mask].mean(1)
                    vals=dict(matching_before=before_m,matching_after=after_m,independent_before=before_i,independent_after=after_i,
                              absolute=sign*(after_i-after_m),incremental=sign*(before_m-after_m-before_i+after_i))
                    for metric,value in vals.items():
                        rows.setdefault((name,k,f,metric),[]).append(value)
    summary={}
    for (name,k,f,metric),v in rows.items():
        summary.setdefault(name,{}).setdefault(k,{}).setdefault(f,{})[metric]=interval(v)
    comparisons={}
    for k in ("hit_pct","miss_mm","forecast_mm"):
        for f in ("both","positive","negative"):
            key=(k,f,"matching_after")
            delta=np.array(rows["direct",*key])-np.array(rows["composed",*key])
            comparisons.setdefault(k,{})[f]=interval(delta)
    hit=comparisons["hit_pct"]["both"]
    miss=summary["direct"]["miss_mm"]
    gates=dict(hit_improvement_10pp=bool(hit["mean"]>=10),lower_matching_miss=bool(comparisons["miss_mm"]["both"]["mean"]<0))
    for f in FAMILIES[:2]:
        gates[f+"_absolute_positive"]=bool(miss[f]["absolute"]["mean"]>0)
        gates[f+"_increment_positive"]=bool(miss[f]["incremental"]["mean"]>0)
    if phase=="confirmation":
        gates["hit_lower_bound_positive"]=bool(hit["lo"]>0)
        gates["increment_lower_bound_positive"]=bool(miss["both"]["incremental"]["lo"]>0)
    return dict(phase=phase,seeds=list(PHASES[phase][0]),models=summary,direct_minus_composed_after=comparisons,
                gates=gates,passed=all(gates.values()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("lock",*PHASES))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.phase=="lock":
        assert not LOCK.exists() and not ROOT.exists()
        LOCK.write_text(json.dumps(hashes(),indent=2))
        return
    if args.phase=="confirmation":
        assert json.loads((HERE/"whole_sequence_development.json").read_text())["passed"]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run,[(args.phase,s) for s in PHASES[args.phase][0]]))
    result=summarize(args.phase)
    (HERE/f"whole_sequence_{args.phase}.json").write_text(json.dumps(result,indent=2))
    print(result["gates"],result["direct_minus_composed_after"]["hit_pct"]["both"],flush=True)


if __name__=="__main__": main()
