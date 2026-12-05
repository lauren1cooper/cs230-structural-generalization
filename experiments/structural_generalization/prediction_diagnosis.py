"""Diagnose the original 3D checkpoints. Only the existing first-decision planner is used."""
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch
from scipy.stats import t

HERE = Path(__file__).resolve().parent
RELIABILITY = HERE.parent / "reach3d_reliability"
sys.path.insert(0, str(HERE.parent / "reach3d_transfer"))
import worlds
import evaluation
import training

RUNS = HERE / "prediction_runs"
DEVELOPMENT = 202612021
HISTORIES = worlds.HISTORIES
SEEDS = worlds.SEEDS


def make_panel(namespace, seed, draw=0):
    worlds.SPLIT["test"] = namespace
    return worlds.panel(int(np.random.SeedSequence([seed, draw]).generate_state(1)[0]))


def options(panel):
    return worlds.physics.candidates(panel["rest"],panel["goal"],int(panel["pool_seeds"][0]))


def distance(first, second):
    return 1000 * np.linalg.norm(first - second, axis=-1)


def interval(values):
    values = np.asarray(values)
    m = float(values.mean())
    h = float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return dict(mean=m,lo=m-h,hi=m+h,repeats=values.tolist())


def outcomes(standard, candidates, panel):
    n = len(panel["rule"])
    choice = distance(candidates,panel["goal"][:,None]).argmin(-1)
    actual = distance(panel["candidate_truth"],panel["goal"][:,None])
    chosen = actual[np.arange(n),choice]
    return dict(standard=distance(standard,panel["standard_truth"]),axis=1000*np.abs(standard-panel["standard_truth"]),
                pool=distance(candidates,panel["candidate_truth"])[:,:,1:].mean(-1),
                miss=chosen,regret=chosen-actual.min(-1),choice=choice,oracle=actual.min(-1))


def baseline(seed,panel,records):
    folder = RELIABILITY/"runs"/f"r{seed}"
    allowed = json.loads((folder/"training_audit.json").read_text())["final_checkpoints"]
    pool = options(panel)
    for arch,method in worlds.MODELS:
        for history in HISTORIES:
            name = f"{history}_{arch}_{method}"
            path=folder/name/"step2400.pt"
            assert training.sha(path)==allowed[name]
            model=training.load_model(path)
            weights=tuple(v.detach() for v in training.private_weights(model.graph,len(pool)))
            cue=model.evidence(panel["trace"],panel["probe"])
            updated=evaluation.adapt(model,weights,None,panel["trace"],panel["probe"],.01)
            std=[]; cand=[]
            for parameters,context in ((weights,None),(updated,cue)):
                std.append(evaluation.forecast(model,parameters,context,panel["rest"],panel["standard_cmd"][:,None])[:,0])
                cand.append(evaluation.forecast(model,parameters,context,panel["rest"],pool))
            records[name]=dict(standard=np.stack(std),candidates=np.stack(cand))
            if cue is not None:
                records[name]["cue"]=cue.numpy()


def save_case(path,panel,records):
    pack={**panel,"candidate_commands":options(panel)}
    for name,rec in records.items():
        for k,v in rec.items():
            assert np.isfinite(v).all()
            pack[f"{name}__{k}"]=v
    worlds.save(path,**pack)


def summarize(files,names):
    allrows={name:[] for name in names}
    cue=[]
    for path in files:
        with np.load(path) as p:
            for model in names:
                run={}
                for key in HISTORIES:
                    prefix=f"{key}_{model}__"
                    run[key]=outcomes(p[prefix+"standard"],p[prefix+"candidates"],p)
                match={}
                for metric in ("standard","axis","miss","regret","pool","choice"):
                    mask=p["rule"]==0
                    shape=(1,len(mask))+(1,)*(run["positive"][metric].ndim-2)
                    match[metric]=np.where(mask.reshape(shape),run["positive"][metric],run["negative"][metric])
                mixed=run["mixed"]
                record={}
                for k in ("standard","axis","miss","regret","pool"):
                    axes=1
                    record[k+"_matching"]=match[k].mean(axes).tolist()
                    record[k+"_independent"]=mixed[k].mean(axes).tolist()
                    diff=(match[k][0]-match[k][1])-(mixed[k][0]-mixed[k][1])
                    record[k+"_benefit"]=diff.mean(0).tolist()
                    if k=="standard":
                        record["family_benefits"]=[float(diff[p["rule"]==r].mean()) for r in (0,1)]
                record["oracle_miss"]=float(mixed["oracle"].mean())
                record["choice_disagreement"]=float((match["choice"][1]!=mixed["choice"][1]).mean())
                allrows[model].append(record)
            key="positive_map_supervised__cue"
            if key in p.files:
                c=p[key][::2]
                x=p["x"][::2]
                block=p["block"][::2]
                for b in np.unique(block):
                    rows=block==b
                    cue.append(dict(seed=path.stem,posture=int(b%2+2),rho=float(np.corrcoef(c[rows],x[rows])[0,1]),
                                    mean=float(c[rows].mean()),raw=c[rows].tolist(),load=x[rows].tolist()))
    return allrows,cue


def main():
    torch.set_num_threads(1)
    files=[]
    for seed in SEEDS:
        p=make_panel(DEVELOPMENT,seed)
        records={}
        baseline(seed,p,records)
        path=RUNS/"development"/f"baseline_{seed}.npz"
        save_case(path,p,records);files.append(path)
    rows,cue=summarize(files,[f"{a}_{m}" for a,m in worlds.MODELS])
    (HERE/"prediction_development.json").write_text(json.dumps(dict(baseline=rows,cue=cue),indent=2))
    for model,measures in rows.items():
        print(model,[(k,round(np.mean([x[k] for x in measures]),2)) for k in ("standard_benefit","pool_benefit","miss_benefit")])
        print("axis means",np.mean([x["axis_benefit"] for x in measures],axis=0))
    print("cue",[(k,np.mean([r["mean"] for r in cue if r["posture"]==k]),np.mean([r["rho"] for r in cue if r["posture"]==k])) for k in (2,3)])

if __name__=="__main__":
    main()
