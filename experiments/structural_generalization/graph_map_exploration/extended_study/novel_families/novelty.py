"""Reconstruct actually experienced task-family permutations and quantify unseen finite-grid patterns."""
import argparse
import json
from data import ROOT,SEEDS,folder,np,panels
from episodes import meta_examples,KS,permutation
from analyze_novel import ci

def source_laws(r,seed,step):
    seen={k:set() for k in KS};gen=np.random.default_rng([43725001,seed])
    for _ in range(step):
        k=KS[gen.integers(3)];seen[k].update(gen.integers(1536,size=24))
    allf=[]
    for k in KS:
        log=[];meta_examples(r,seed,1536,k,False,law_log=log)
        allf.extend(np.asarray(log)[sorted(seen[k])])
    return np.asarray(allf)
def permutations(x,functions):
    reg=np.zeros((len(x),7,2));reg[:,0,0]=x
    a=x[:,None]*np.pi*np.arange(1,7)[None]
    reg[:,1:,0]=np.sin(a);reg[:,1:,1]=np.cos(a)
    values=functions.reshape(len(functions),14)@reg.reshape(len(x),14).T
    ranks=values.argsort(1,kind="stable").argsort(1,kind="stable")
    np.testing.assert_array_equal(ranks[0],permutation(x,functions[0]))
    return ranks
def run(phase):
    rows=[];stats=[]
    for s in SEEDS[phase]:
        src=folder(phase,s)
        step=json.loads((src/"map_settings.json").read_text())["validation"]["attention"]["selected_step"]
        r=panels._read(src/"representation.npz");h=panels._read(src/"histories.npz")
        source=source_laws(r,s,step)
        mins=[];exact=[]
        for j,x in enumerate(r["target_levels"]):
            perm=permutations(x,source)
            target=h["target_index"][:,j]
            diff=np.mean(np.abs(target[:,None]-perm[None]),axis=-1)
            mins.append(diff.min(1));exact.append((diff==0).sum(-1))
        mins=np.stack(mins,axis=1);exact=np.stack(exact,axis=1)
        details={"seed":s,"step":step,"distinct_episode_ids_used":len(source),"nearest_mean_rank_displacement":mins.tolist(),
                 "exact_counterparts_among_used_episodes":exact.tolist()}
        one={}
        with np.load(src/"attention.npz") as d:
            mh=(.75*d["lawful_hit"][:,:,1]+.25*d["independent_hit"][:,:,1]).mean((1,4)).transpose(0,2,1)*100
            md=(.75*d["lawful_miss"][:,:,1]+.25*d["independent_miss"][:,:,1]).mean((1,4)).transpose(0,2,1)
        for label,sl in (("simple",slice(0,2)),("smooth",slice(2,10)),("rough",slice(10,18))):
            dd=mins[sl];good=mh[sl];mis=md[sl]
            one[label+"/exact_pct"]=float(100*(dd==0).mean())
            one[label+"/one_or_more_pct"]=float(100*(dd>=1).mean())
            one[label+"/mean_nearest_ranks"]=float(dd.mean())
            for kind,mask in (("exact",dd==0),("different",dd>0),("at_least_one",dd>=1)):
                stem=label+"/"+kind+"/";one[stem+"cases"]=int(mask.sum())
                if mask.any():
                    hm=good[mask].mean(0);mm=mis[mask].mean(0)
                    for j,role in enumerate(("matching","permuted","independent","opposite")):
                        one[stem+role+"_hit"]=float(hm[j]);one[stem+role+"_miss"]=float(mm[j])
                    one[stem+"permutation_gap"]=float(hm[0]-hm[1])
        rows.append(details);stats.append(one)
    def interval(v):
        a=ci(v)
        if len(v)==1:a["lo"]=None;a["hi"]=None
        a["n_cohorts"]=len(v)
        return a
    summary={k:interval([row[k] for row in stats if k in row]) for k in set.union(*(set(s) for s in stats))}
    (ROOT/(phase+"_novelty.json")).write_text(json.dumps(dict(summary=summary,rows=rows),allow_nan=False,separators=(",",":")))
    print({k:round(summary[k]["mean"],2) for k in ("smooth/exact_pct","smooth/mean_nearest_ranks","rough/exact_pct","rough/mean_nearest_ranks")})
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=SEEDS);p=a.parse_args();run(p.phase)

