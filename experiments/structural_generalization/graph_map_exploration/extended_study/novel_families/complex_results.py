"""Summarize paired changes in actual hit/miss as local oscillations or unknown sign counts rise."""
import argparse
import json
from analyze_novel import ROOT,SETS,ci as cohort_interval,np,K,ROLES

def ci(values):
    report=cohort_interval(values)
    if len(values)==1:report["lo"]=None;report["hi"]=None
    report["n_cohorts"]=len(values)
    return report
BLOCKS=(1,2,4,8)
def get(path,observer_path=None):
    with np.load(path) as z:
        d={k:z[k] for k in z.files if k in ("choice","lawful_hit","independent_hit","lawful_miss","independent_miss",
          "lawful_forecast_mse","independent_forecast_mse","lawful_brier","independent_brier","covered","informative","true_sign_posterior")}
    out={};B=4
    masks={}
    if observer_path is not None:
        with np.load(observer_path) as a:
            for key in ("covered","informative"):masks[key]=a[key][:,:,:,0]
    for metric in ("hit","miss","forecast_mse","brier"):
        if "lawful_"+metric not in d:continue
        a=d["lawful_"+metric];b=d["independent_"+metric]
        assert a.shape[0]%B==0
        for rho in (0,.75,1):
            mix=(rho*a+(1-rho)*b).reshape(B,-1,4,3,4,4,32)
            vals=mix.mean(axis=(1,2,5,6))
            if metric=="hit":vals*=100
            if metric=="forecast_mse":vals=np.sqrt(vals)
            for n,data in zip(BLOCKS,vals):
                for k,byrole in zip(K,data):
                    pre=f"{n}/{rho:g}/{k}/"
                    for j,label in enumerate(ROLES):out[pre+label+"/"+metric]=float(byrole[j])
                    for j,label in ((1,"vs_permuted"),(2,"vs_independent")):out[pre+label+"/"+metric]=float(byrole[0]-byrole[j])
            if masks and rho==.75 and metric in ("hit","miss"):
                flat=mix[:,:,:,:,0]
                for label,m in masks.items():
                    mask=m.reshape(flat.shape)
                    for sign,used in ((label,mask),("un"+label,~mask)):
                        for i,n in enumerate(BLOCKS):
                            for j,k in enumerate(K):
                                s=used[i,:,:,j].sum();pre=f"block_evidence/{n}/{k}/{sign}"
                                out[pre+"/cases"]=float(s)
                                if s:
                                    val=flat[i,:,:,j][used[i,:,:,j]].mean()*(100 if metric=="hit" else 1)
                                    out[pre+"/"+metric]=float(val)
    if "true_sign_posterior" in d:
        a=d["true_sign_posterior"].reshape(B,-1,4,3,4,4,32)
        for i,n in enumerate(BLOCKS):
            for j,k in enumerate(K):
                out[f"{n}/0.75/{k}/matching/true_sign_posterior"]=float(a[i,:,:,j,0].mean())
    return out
def run(phase,partial):
    methods={"complex_runs":("background_policy","kernel","set","attention"),"complex_training_runs":("diverse","mixed"),
             "bits_runs":("kernel","attention","informed_observer")}
    result={};contrasts={};coords={}
    for root,names in methods.items():
        ids=list(SETS[phase])[:(12 if root=="complex_runs" else 8)]
        for name in names:
            sets=[];found=[]
            for s in ids:
                folder=ROOT/root/phase/f"r{s}";file=folder/(name+".npz")
                if file.is_file():
                    sets.append(get(file,folder/"informed_observer.npz" if root=="bits_runs" else None));found.append(s)
                elif not partial:raise ValueError(str(file))
            if not sets:continue
            label=root+"/"+name
            result[label]={k:ci(v) for k in set.union(*(set(m) for m in sets)) if len(v:=[m[k] for m in sets if k in m])>0}
            comp={}
            for rho in (0,.75,1):
                for k in K:
                    for role in (*ROLES,"vs_permuted","vs_independent"):
                        for metric in ("hit","miss","forecast_mse","brier"):
                            f=f"{rho:g}/{k}/{role}/{metric}"
                            if "8/"+f in sets[0]:comp[f]=ci([m["8/"+f]-m["1/"+f] for m in sets])
            contrasts[label]=comp;coords[label]=found
            print(label,len(sets),[round(result[label][f"{n}/0.75/16/vs_independent/hit"]["mean"],2) for n in BLOCKS],flush=True)
    registries={}
    for root in methods:
        docs=[json.loads(p.read_text()) for p in sorted((ROOT/root/phase).glob("r*/construction.json"))]
        if docs:
            ds=[d["opportunity"][0] for d in docs]
            registries[root]={k:ci([x[k] for x in ds]) for k in ("known_family_max","family_blind_max","available")}
    f=ROOT/(phase+"_matched_complexity"+("_partial" if partial else "")+".json")
    f.write_text(json.dumps(dict(cohorts=coords,models=result,eight_minus_one=contrasts,opportunity=registries),
        separators=(",",":"),allow_nan=False))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=("development","final"));a.add_argument("--partial",action="store_true")
    v=a.parse_args();run(v.phase,v.partial)
