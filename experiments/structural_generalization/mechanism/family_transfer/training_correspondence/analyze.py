"""Aggregate the controlled-source correspondence experiment across training draws and target panels."""
from collections import defaultdict
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from score import HERE,SEEDS,PANELS,BLOCKS,CROSS,DONORS,HIST,pp,config,read,RAW

def crossed(a,level):
    n,m=a.shape
    row=a.mean(1);col=a.mean(0);mean=a.mean()
    d=dict(mean=float(mean),source_means=row.tolist(),panel_means=col.tolist())
    if m>1 and n>1:
        shared=a-row[:,None]-col[None,:]+mean
        ms=(shared**2).sum()/((n-1)*(m-1))
        a0=max(0.,row.var(ddof=1)-ms/m)/n
        b0=max(0.,col.var(ddof=1)-ms/n)/m
        c0=ms/(m*n)
        width=t.ppf((1+level)/2,min(n,m)-1)*np.sqrt(a0+b0+c0)
        d.update(lo=float(mean-width),hi=float(mean+width),level=level,
                source_se=np.sqrt(a0),panel_se=np.sqrt(b0),interaction_se=np.sqrt(c0))
    return d


def scores(data,physical,results,stage,branch):
    graph=branch.split("_")[0]
    key=branch if stage=="active" else graph+"_zero"
    fields=np.stack([results[f"{h}_{key}"] for h in HIST]).astype(float)
    keyfix=branch+"_fixed" if stage=="active" else graph+"_fixed_zero"
    fixed=np.stack([results[f"{h}_{keyfix}"] for h in HIST]).astype(float)
    goal=data["goals"]
    picks=np.linalg.norm(fields-goal[None,None,:,None],axis=-1).argmin(-1)
    if stage=="active":
        for h,idx in zip(HIST,picks):np.testing.assert_array_equal(idx,results[f"{h}_{branch}_pick"])
    truth=physical["truth"]
    d=1000*np.linalg.norm(truth-goal[None,None,:,None],axis=-1)
    x,y,ai=np.indices((16,16,3))
    selected=np.stack([d[x,y,ai,idx[x,ai]] for idx in picks])
    metrics={"miss":selected,"hit":100*(selected<=10)}
    err=1000*np.linalg.norm(fields[:,:,None]-truth[None],axis=-1).mean(-1)
    metrics["forecast"]=err
    fe=1000*np.linalg.norm(fixed[:,:,None]-physical["fixed_truth"][None],axis=-1)
    metrics["fixed"]=np.broadcast_to(fe[...,None],selected.shape)
    w=pp.weights()/16
    out={}
    for k,v in metrics.items():
        mu=np.einsum("sxy,hxya->sha",w,v)
        matched=np.stack([mu[0,0],mu[1,1]])
        wrong=np.stack([mu[0,1],mu[1,0]])
        ind=mu[:,2]
        avg=(matched+wrong)/2
        direction=1 if k=="hit" else -1
        for n,value in (("matched",matched),("opposite",wrong),("ind",ind),("random",avg),
                   ("pair",direction*(matched-avg)),("gain",direction*(matched-ind)),
                   ("nonspecific",direction*(avg-ind))):
            out[k+"/"+n]=value
        np.testing.assert_allclose(out[k+"/pair"]+out[k+"/nonspecific"],out[k+"/gain"],atol=1e-10)
    for h in (0,1):
        matching=picks[h]; twin=picks[1-h]
        dif=np.any(data["bank"][np.arange(3),matching]!=data["bank"][np.arange(3),twin],axis=(-1,-2))
        out.setdefault("switch/match_wrong",[]).append(100*dif.mean(0))
    out["switch/match_wrong"]=np.stack(out["switch/match_wrong"])
    return out


def main(phase):
    config()
    seeds=SEEDS[phase];panels=range(PANELS[phase])
    data=defaultdict(list)
    for p in panels:
        for b in range(BLOCKS[phase]):
            pub=read(pp.path(phase,p,b,"public"));phys=read(pp.path(phase,p,b,"physics"))
            for s in seeds:
                r=read(pp.path(phase,p,b,f"correspondence_r{s}"))
                accr={}
                for stage in ("active","zero"):
                    for branch in (CROSS+DONORS if stage=="active" else CROSS):
                        val=scores(pub,phys,r,stage,branch)
                        for k,out in val.items():accr[stage+"/"+branch+"/"+k]=out
                # Contrasts use signed policy-pairing information on the same training/target cell.
                for metric in ("miss","hit","forecast","fixed"):
                    for role in ("pair","gain"):
                        vals={k:accr[f"active/{k}/{metric}/{role}"] for k in CROSS}
                        nn,nb,bn,bb,plain=(vals[k] for k in CROSS)
                        for label,v in (("training_pairing",nn-bb),("head_on_broken",bn-bb),
                               ("graph_with_broken_head",nb-bb),("head_on_native",nn-nb),
                               ("graph_with_native_head",nn-bn),("factorial_interaction",nn-nb-bn+bb),
                               ("map_over_plain",nn-plain),
                               ("signed_head_on_common_host",accr[f"active/common_native/{metric}/{role}"]-
                                   accr[f"active/common_broken/{metric}/{role}"]),
                               ("intact_test_cue",nn-accr[f"zero/native_native/{metric}/{role}"]),
                               ("broken_test_cue",bb-accr[f"zero/broken_broken/{metric}/{role}"])):
                            accr[f"contrast/{label}/{metric}/{role}"]=v
                for k,v in accr.items():
                    for group,vals in (("up",v[:,0]),("tilt",v[:,1:])):
                        data[group+"/"+k,s,p].append(float(vals.mean()))
    keys=sorted({k[0] for k in data})
    estimates={}
    matrices={}
    for k in keys:
        arr=np.array([[np.mean(data[k,s,p]) for p in panels] for s in seeds])
        level=.975 if k in ("tilt/contrast/training_pairing/miss/pair","tilt/contrast/head_on_broken/miss/pair") else .95
        estimates[k]=crossed(arr,level)
        matrices[k]=arr
    np.savez_compressed(HERE/f"fit_panel_{phase}.npz",**matrices)
    (HERE/f"estimates_{phase}.json").write_text(json.dumps(estimates,indent=1))
    for key in ("tilt/contrast/training_pairing/miss/pair","tilt/contrast/head_on_broken/miss/pair",
        "tilt/active/native_native/miss/gain","tilt/active/broken_broken/miss/gain"):
        print(key,estimates[key],flush=True)


if __name__=="__main__":main(sys.argv[1])
