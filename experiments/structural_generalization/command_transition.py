"""Evaluate a directly learned held-command joint transition in precommitted 3D reaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
from scipy.stats import t
from prediction_confirm import load_source,assignment_function
from prediction_models import EndpointMap,ridge
from sequence_reach import common_library,rollout_sequence,worlds,physics,digest

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"reach3d_reliability"
RUNS=HERE/"prediction_runs"/"command_transition"
LOCK=HERE/"command_transition_lock.json"
FAMILIES=("positive","negative","mixed")
SEEDS={"development":(101,202,303,404,505),"confirmation":(8101,8202,8303,8404,8505,8606,8707,8808)}
PANEL_SEEDS={"development":27125301,"confirmation":27125303}


class CommandTransition(EndpointMap):
    def fit(self,lower,probe,upper,query):
        # Reuse the direct endpoint model's fitted source-only input transformations.
        super().fit(lower,probe,upper,query)
        cue=self.cue.predict(lower,probe)
        design=self.inputs(upper[:,0],query[:,0],cue)
        self.coef=ridge(design,upper[:,-1]-upper[:,0],1.)
        return self

    def predict_sequence(self,rest,commands,cue):
        state=np.broadcast_to(rest[:,None],(*commands.shape[:2],8)).copy()
        cue=np.broadcast_to(cue[:,None],commands.shape[:2])
        for k in range(commands.shape[2]):
            state=state+self.inputs(state,commands[:,:,k],cue)@self.coef
        assert np.isfinite(state).all()
        return physics.hand(state)


def source_files():
    files=[Path(__file__),HERE/"command_transition_protocol.md",HERE/"prediction_models.py",
           HERE/"sequence_reach.py",HERE/"prediction_confirm.py",OLD/"train.py",
           HERE.parent/"interception_transfer"/"reliability.py",Path(physics.__file__),Path(worlds.__file__)]
    return {p.relative_to(HERE.parent).as_posix():digest(p) for p in files}


def source_training(seed,phase,folder):
    if phase=="development": return OLD/"runs"/f"r{seed}"
    generator=load_source("joint_command_source",OLD/"train.py")
    assignments=assignment_function()
    def loads(rep,split):
        levels,idx,vertical=assignments(rep,split)
        return levels,idx,{h:vertical[p] for h,p in generator.MATCH.items()},{}
    generator.source_assignments=loads
    generator.SPLITS={"train":27125302}
    generator.generate_split(seed,"train",folder)
    return folder


def create_panel(phase,seed):
    rng=lambda stream: np.random.default_rng([PANEL_SEEDS[phase],seed,stream])
    initial,rest,goal=worlds.bases(rng(0),4,True)
    strengths=rng(1)
    lo,hi=strengths.uniform(.20,.42,4),strengths.uniform(.62,.88,4)
    draws=rng(2).integers(2**30,size=(4,3))
    result=[]
    for b in range(4):
        bank=common_library(rest[b],goal[b],draws[b],3)[3]
        x=np.repeat([-hi[b],-lo[b],lo[b],hi[b]],2); family=np.tile([0,1],4)
        y=np.where(family==0,x,-x)
        start=np.broadcast_to(initial[b],(8,8))
        probe=worlds.motor(start,worlds.X)
        trace=worlds.record(start,probe,x,np.zeros(8))
        truth=rollout_sequence(rest[b],bank[None],x[:,None],y[:,None])
        for i in range(8):
            result.append(dict(family=family[i],rest=rest[b],goal=goal[b],bank=bank,x=x[i],y=y[i],
                               trace=trace[i],probe=np.repeat(probe[i,None],8,axis=0),truth=truth[i],block=b))
    p={k:np.stack([row[k] for row in result]) for k in result[0]}
    for key in ("trace","probe","rest","goal","bank"):
        np.testing.assert_array_equal(p[key][::2],p[key][1::2])
    return p


def run(args):
    phase,seed=args
    assert json.loads(LOCK.read_text())==source_files()
    folder=RUNS/phase/f"r{seed}"
    folder.mkdir(parents=True,exist_ok=False)
    source=source_training(seed,phase,folder)
    panel=create_panel(phase,seed)
    worlds.save(folder/"panel.npz",**panel)
    for history in FAMILIES:
        path=source/f"{history}_train.npz"
        with np.load(path) as data:
            assert not np.intersect1d(panel["x"],data["xs"]).size
            model=CommandTransition().fit(*(data[k] for k in ("lower","probe","upper","query")))
        cue=model.cue.predict(panel["trace"],panel["probe"])
        pred=np.stack([model.predict_sequence(panel["rest"],panel["bank"],c) for c in (np.zeros_like(cue),cue)])
        np.testing.assert_allclose(pred[:,::2],pred[:,1::2],atol=1e-12,rtol=0)
        choice=np.linalg.norm(pred-panel["goal"][:,None],axis=-1).argmin(axis=-1)
        raw=panel["truth"][np.arange(len(cue)),choice]
        replay=rollout_sequence(panel["rest"],panel["bank"][np.arange(len(cue)),choice],panel["x"],panel["y"])
        np.testing.assert_allclose(raw,replay,atol=1e-12,rtol=0)
        worlds.save(folder/f"{history}.npz",prediction=pred,choice=choice,actual=raw,
                    miss=1000*np.linalg.norm(raw-panel["goal"],axis=-1),
                    forecast=1000*np.linalg.norm(pred-panel["truth"],axis=-1).mean(-1),
                    cue=cue,coef=model.coef,center=model.center,posture_sd=model.posture_sd,motion_sd=model.motion_sd,
                    cue_center=model.cue.center,cue_neutral=model.cue.neutral,cue_coef=model.cue.coef,cue_scale=model.cue.scale,
                    source_sha=digest(path),lock_sha=digest(LOCK))


def interval(x):
    x=np.asarray(x)
    mean=x.mean()
    margin=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=mean,lo=mean-margin,hi=mean+margin,repeats=x.tolist())


def summarize(phase):
    rows={}
    for seed in SEEDS[phase]:
        folder=RUNS/phase/f"r{seed}"
        with np.load(folder/"panel.npz") as p: family=p["family"]
        records={}
        for h in FAMILIES:
            with np.load(folder/f"{h}.npz") as d: records[h]={"miss":d["miss"],"forecast":d["forecast"],"hit":100.*(d["miss"]<=10)}
        for metric in ("miss","forecast","hit"):
            m=np.where(family==0,records["positive"][metric],records["negative"][metric])
            ind=records["mixed"][metric]
            for f,mask in (("both",np.ones(len(family),bool)),("positive",family==0),("negative",family==1)):
                mb,ma=m[:,mask].mean(1); ib,ia=ind[:,mask].mean(1)
                sign=-1 if metric=="hit" else 1
                vals=dict(matching_before=mb,matching_after=ma,independent_before=ib,independent_after=ia,
                          gain=sign*(mb-ma-ib+ia),absolute_after_advantage=sign*(ia-ma))
                cell=rows.setdefault(f"{f}/{metric}",{})
                for key,value in vals.items(): cell.setdefault(key,[]).append(value)
    out={k:{n:interval(v) for n,v in cell.items()} for k,cell in rows.items()}
    effect=out["both/miss"]["gain"]
    common=all(out[f"{f}/miss"]["gain"]["mean"]>0 for f in FAMILIES[:2]) and out["both/miss"]["absolute_after_advantage"]["mean"]>0
    passed=bool(common and (effect["mean"]>=2 if phase=="development" else effect["lo"]>0))
    result=dict(phase=phase,passed=passed,estimates=out)
    (HERE/f"command_transition_{phase}.json").write_text(json.dumps(result,indent=2))
    print(phase,passed,effect,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("lock",*SEEDS));p.add_argument("--workers",type=int,default=2)
    arg=p.parse_args()
    if arg.phase=="lock":
        assert not LOCK.exists() and not RUNS.exists()
        assert json.loads((HERE/"sequence_confirmation.json").read_text())["selected"]==3
        LOCK.write_text(json.dumps(source_files(),indent=2))
    else:
        if arg.phase=="confirmation": assert json.loads((HERE/"command_transition_development.json").read_text())["passed"]
        with ProcessPoolExecutor(max_workers=arg.workers) as pool:
            list(pool.map(run,[(arg.phase,s) for s in SEEDS[arg.phase]]))
        summarize(arg.phase)
