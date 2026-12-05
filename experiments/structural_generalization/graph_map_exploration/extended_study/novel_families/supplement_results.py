"""Pair primary and supplementary outcomes by repeat, including each randomized group's change."""
import argparse
import json
from pathlib import Path
from analyze_novel import ROOT,SETS,ci,metrics,np
CORE=("background","kernel","affine","local_linear","set","attention","gp","robust_gp")
def path(component,phase,seed,name):
    folder={"core":"runs","energy":"portability_runs","clean":"landing_runs","noise5":"landing_runs",
        "curriculum":"diversity_runs","observed_shuffle":"shuffle_runs","alignment":"alignment_runs"}[component]
    out=ROOT/folder/phase/f"r{seed}"
    if component in ("clean","noise5"):out=out/component
    return out/(("background_policy" if name=="background" else name)+".npz")
def estimate(values,keys):return {k:ci([v[k] for v in values]) for k in keys}
def compare(A,B):
    ids=sorted(set(A)&set(B));assert ids
    k0=next(iter(A[ids[0]]))
    return {k:ci([A[s][k]-B[s][k] for s in ids]) for k in A[ids[0]]}
def target(v,fam="smooth",rho=.75,k=16):
    return {r:{m:v[f"{fam}/{rho:g}/{k}/{r}/{m}"] for m in ("hit","miss","forecast_mse","brier")}
       for r in ("matching","permuted","independent","opposite","vs_permuted","vs_independent")}
def behavior(values):
    answer={}
    for fam in ("simple","smooth","rough"):
        for rho in (0,.75,1):
            for k in (4,16,64):
                key=f"{fam}/{rho:g}/{k}"
                for m in ("hit","miss","forecast_mse","brier"):
                    for a in ("matching","permuted","independent","opposite","vs_permuted","vs_independent"):
                        field=f"{key}/{a}/{m}"
                        answer[field]=ci([row[field] for row in values])
    return answer
def run(phase,partial):
    plan={"core":CORE}
    if phase!="qualification":
        plan.update(energy=("background","kernel","set","attention"),clean=("background","kernel","attention"),
                   noise5=("background","kernel","attention"),curriculum=("independent","signed","four","diverse","mixed","diverse_long"),
                   observed_shuffle=("kernel","attention"),alignment=("rotated",))
    allrows={};detail={};sizes={}
    for section,names in plan.items():
        ids=list(SETS[phase])
        if section not in ("core","observed_shuffle"):ids=ids[:8]
        for name in names:
            rows={s:metrics(path(section,phase,s,name)) for s in ids if path(section,phase,s,name).is_file()}
            if not partial and len(rows)!=len(ids):raise ValueError((section,name,sorted(set(ids)-set(rows))))
            if not rows:continue
            key=f"{section}/{name}";allrows[key]=rows;sizes[key]=list(rows)
            detail[key]=behavior(list(rows.values()))
            if name=="attention" or section=="curriculum":
                print(key,len(rows),[round(detail[key][f"smooth/0.75/16/{r}/hit"]["mean"],1) for r in ("matching","permuted","independent")],flush=True)
    pairs={}
    def pair(a,b):
        if a in allrows and b in allrows and (set(allrows[a])&set(allrows[b])):
            paired=compare(allrows[a],allrows[b])
            pairs[a+" minus "+b]={k:v for k,v in paired.items() if k.startswith(("smooth/0.75/","rough/0.75/","simple/0.75/","smooth/0/"))}
    for name in CORE:
        if name!="background":pair("core/"+name,"core/background")
    for name in CORE:
        if name!="attention":pair("core/attention","core/"+name)
    for name in ("independent","signed","four","mixed","diverse_long"):pair("curriculum/diverse","curriculum/"+name)
    pair("curriculum/diverse","alignment/rotated");pair("curriculum/mixed","curriculum/diverse");pair("curriculum/diverse_long","curriculum/diverse")
    for section in ("energy","clean","noise5","observed_shuffle"):
        for name in ("kernel","attention"):pair(section+"/"+name,"core/"+name)
    pair("noise5/attention","clean/attention")
    # Expose changes as experience increases, with identical training repeats.
    dose={}
    for key,rows in allrows.items():
        if key.split("/")[0] in ("core","energy","clean","noise5"):
            bg=key.split("/")[0]+"/background"
            if bg not in allrows:continue
        else:bg="core/background"
        dose[key]={}
        for fam in ("smooth","rough","simple"):
            for k,k0 in ((4,0),(16,4),(64,16),(64,0)):
                for role in ("matching","permuted","independent","vs_permuted"):
                    for metric in ("hit","miss","forecast_mse"):
                        a=f"{fam}/0.75/{k}/{role}/{metric}"
                        b=f"{fam}/0.75/{k0 or 4}/{role}/{metric}"
                        vv=[row[a]-(row[b] if k0 else allrows[bg][s][b]) for s,row in rows.items() if k0 or s in allrows[bg]]
                        if vv:dose[key][f"{fam}/{k}-{k0}/{role}/{metric}"]=ci(vv)
    dest=ROOT/(f"{phase}_supplement"+("_partial" if partial else "")+".json")
    dest.write_text(json.dumps(dict(cohorts=sizes,models=detail,paired=pairs,dose=dose),allow_nan=partial,separators=(",",":")))
    return detail,pairs
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=SETS);a.add_argument("--partial",action="store_true");p=a.parse_args();run(p.phase,p.partial)
