"""Estimate across-source uncertainty for first decisions in genuinely new relationship families."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
SETS={"development":range(351101,351105),"qualification":range(352101,352105),"final":range(353101,353113)}
K=(4,16,64);ROLES=("matching","permuted","independent","opposite")
FAMILY={"simple":slice(0,2),"smooth":slice(2,10),"rough":slice(10,18)}
def ci(x):
    x=np.asarray(x);mu=x.mean(axis=0)
    half=t.ppf(.975,len(x)-1)*x.std(0,ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.full_like(mu,np.nan)
    return dict(mean=mu.tolist(),lo=(mu-half).tolist(),hi=(mu+half).tolist(),repeats=x.tolist())
def metrics(file):
    with np.load(file) as d:
        result={}
        for metric in ("hit","miss","forecast_mse","brier"):
            a=d["lawful_"+metric];b=d["independent_"+metric]
            assert a.shape==b.shape==(18,4,3,4,4,32)
            for rho in (0,.75,1):
                mix=rho*a+(1-rho)*b
                for name,ids in FAMILY.items():
                    all_m=mix[ids].mean(axis=(0,1,4,5))
                    if metric=="hit":all_m*=100
                    if metric=="forecast_mse":all_m=np.sqrt(np.maximum(all_m,0))
                    for i,k in enumerate(K):
                        for j,label in enumerate(ROLES):
                            result[f"{name}/{rho:g}/{k}/{label}/{metric}"]=float(all_m[i,j])
                        for j,label in ((1,"vs_permuted"),(2,"vs_independent")):
                            result[f"{name}/{rho:g}/{k}/{label}/{metric}"]=float(all_m[i,0]-all_m[i,j])
        return result
def bounds(out):
    with np.load(out/"targets.npz") as d:
        goal=d["goal"];truth=d["truth"]
    with np.load(out/"histories.npz") as h:idx=h["target_index"].reshape(18,128)
    with np.load(out/"representation.npz") as a:pred=a["predicted"].reshape(128,16,32,3)
    ds=1000*np.linalg.norm(truth-goal[:,None,None,None],axis=-1).reshape(128,32,32)
    allowed=ds<=10
    p=np.arange(128);lawhit=allowed[p[None],idx];lawdist=ds[p[None],idx]
    predicted=1000*np.linalg.norm(pred-np.repeat(goal,32,axis=0)[:,None,None],axis=-1)
    pure=predicted.argmin(-1)
    usable=np.take_along_axis(ds,pure[:,None],axis=-1).min(-1)<=10
    outmetrics={}
    for rho in (0,.75,1):
        reward=rho*lawhit+(1-rho)*allowed.mean(1)
        for name,ids in FAMILY.items():
            # The policy can know the true new family and x but not which independent exception occurs.
            outmetrics[f"{name}/{rho:g}/known_family_max_hit"]=100*reward[ids].max(-1).mean()
            outmetrics[f"{name}/{rho:g}/no_family_max_hit"]=100*reward[ids].mean(0).max(-1).mean()
            law_avail=(lawdist.min(-1)<=10)
            outmetrics[f"{name}/{rho:g}/available"]=100*(rho*law_avail[ids].mean()+(1-rho)*(ds.min(-1)<=10).mean())
            outmetrics[f"{name}/{rho:g}/possible_bin_action_hindsight"]=100*(rho*usable[p[None],idx[ids]].mean()+(1-rho)*usable.mean())
    return outmetrics

def analyze(phase,allow_partial=False):
    ids=SETS[phase];main={}
    for m in ("background","affine","local_linear","kernel","set","attention"):
        series=[]
        for s in ids:
            out=ROOT/"runs"/phase/f"r{s}"
            path=out/(("background_policy" if m=="background" else m)+".npz")
            if not path.exists():continue
            series.append(metrics(path))
        if not series or len(series)!=len(ids) and not allow_partial:continue
        main[m]={k:ci([a[k] for a in series]) for k in series[0]}
    if "background" in main:
        baseline=main["background"]
        for model,series in main.items():
            for key,value in list(baseline.items()):
                if "/4/" in key:series[key.replace("/4/","/0/")]=value
    oracle=[bounds(ROOT/"runs"/phase/f"r{s}") for s in ids if (ROOT/"runs"/phase/f"r{s}"/"background.npz").exists() and (ROOT/"runs"/phase/f"r{s}"/"histories.npz").exists()]
    cap={k:ci([a[k] for a in oracle]) for k in oracle[0]} if oracle else {}
    out=dict(phase=phase,models=main,oracle=cap,seeds=list(ids))
    if allow_partial:
        for k,a in main.items():
            print(k,[round(a[f"smooth/0.75/16/{r}/hit"]["mean"],1) for r in ("matching","permuted","independent")],len(a["smooth/0.75/16/matching/hit"]["repeats"]))
    else:
        if len(main)!=6 or len(oracle)!=len(ids):raise RuntimeError("Incomplete phase")
        file=ROOT/f"{phase}_summary.json";file.write_text(json.dumps(out,separators=(",",":"),allow_nan=False))
        for k,a in main.items():print(k,[round(a[f"smooth/0.75/16/{r}/hit"]["mean"],1) for r in ("matching","permuted","independent","opposite")])
    return out
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=SETS);a.add_argument("--partial",action="store_true");p=a.parse_args();analyze(p.phase,p.partial)
