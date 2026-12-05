"""Reconstruct control and prediction metrics from simulator paths and verify the locked contrasts."""
import csv,itertools,json
from statistics import mean
from compare import *
def save_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def audit_screen():
    with (ROOT/"screen.csv").open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==144
    for kind,b in itertools.product(MECHANISMS,range(6)):
        trial=json.loads((ROOT/"runs"/"screen"/f"{kind}_{b}.json").read_text())
        rng=np.random.default_rng([2947301,b]);init,rest,goal=starts(rng,bool(b%2))
        for r in trial:
            states=np.array(r["states"]);motors=np.array(r["commands"])
            np.testing.assert_allclose(states[0],rest)
            np.testing.assert_allclose(np.diff(states[:,0]),.16,atol=1e-10)
            match=next(s for s in rows if s["kind"]==kind and int(s["block"])==b and s["rule"]==r["rule"] and float(s["x"])==r["x"])
            np.testing.assert_allclose(1000*np.linalg.norm(tip(states[-1,1:4])-goal),float(match[r["planner"]]))
            # Replay one actual decision for each oracle/controller path.
            k=b%DECISIONS
            w=World(kind,r["x"],second(r["x"],r["rule"]),init[4:6])
            np.testing.assert_allclose(w.move(states[k],motors[k:k+1])[0,-1],states[k+1],atol=1e-9)

def get_rows(selected):
    conditions=[]; audits=0
    for kind,rep in itertools.product(selected,REPS):
        base=ROOT/"runs"/kind/f"r{rep}";panel=read(base/"test.npz");n=len(panel["x"])
        assert n==96
        goal=panel["goal"];truth=panel["truth"];row=np.arange(n)
        true_choice=np.argmin(np.linalg.norm(truth-goal[:,None],axis=-1),axis=1)
        angles=panel["angles"][:,0]
        true_sign=np.sign(angles[row,true_choice])
        for source in SOURCES:
            train=read(base/f"{source}.npz");val=read(base/f"{source}_val.npz")
            assert len(train["lower"])==1024 and len(np.unique(train["world"]))==32
            assert set(panel["x"]).isdisjoint(train["xs"]) and set(panel["x"]).isdisjoint(val["xs"])
            np.testing.assert_array_equal(np.sort(train["xs"]),np.sort(train["ys"]))
            if source=="shuffled":
                assert abs(np.corrcoef(train["xs"],train["ys"])[0,1])<.08
            else:np.testing.assert_allclose(train["ys"],second(train["xs"],source))
            for method in ("supervised","grbal"):
                folder=base/f"{source}_{method}";z=read(folder/"outcomes.npz")
                assert z["checkpoint"]==sha(folder/"selected.pt") and z["test_panel"]==sha(base/"test.npz")
                payload=torch.load(folder/"selected.pt",weights_only=False,map_location="cpu")
                assert payload["step"]==2400 and payload["method"]==method and payload["arch"]=="graph"
                states=z["states"];pred=z["predictions"];choices=z["choices"]
                assert pred.shape==(2,n,DECISIONS,N,2) and np.isfinite(pred).all()
                np.testing.assert_allclose(states[0,:,0],panel["rest"])
                np.testing.assert_array_equal(states[1,:,0],states[0,:,0])
                np.testing.assert_allclose(np.diff(states[:,:,:,0],axis=2),.16,atol=1e-9)
                np.testing.assert_array_equal(np.argmin(np.linalg.norm(pred-goal[None,:,None,None,:],axis=-1),axis=-1),choices)
                dist=1000*np.linalg.norm(tip(states[:,:,-1,1:4])-goal,axis=-1)
                load_dist=1000*np.linalg.norm(states[:,:,-1,4:6]-goal,axis=-1)
                err=1000*np.linalg.norm(pred[:,:,0,1:]-truth[None,:,1:],axis=-1).mean(-1)
                # A different case per fit, both recording branches, direct single-trajectory physics & network.
                i=(rep+SOURCES.index(source)*5+int(method=="grbal"))%n;k=(rep+SOURCES.index(source))%DECISIONS
                w=World(kind,panel["x"][i],panel["y"][i],panel["init"][i,4:6])
                first=options(panel["rest"][i:i+1],goal[i],angles[i],panel["amps"][i,0])[0]
                np.testing.assert_allclose(tip(w.move(panel["rest"][i],first)[:,-1,1:4]),truth[i],atol=1e-9)
                net=load_predictor(folder/"selected.pt")
                for c in range(2):
                    live=states[c,i,k];opts=options(live[None],goal[i],panel["angles"][i,k],panel["amps"][i,k])
                    cmd=opts[0,choices[c,i,k]];np.testing.assert_allclose(cmd,z["commands"][c,i,k])
                    np.testing.assert_allclose(w.move(live,cmd[None])[0,-1],states[c,i,k+1],atol=1e-9)
                    trace=panel["trace"][i];probe=panel["probe"][i]
                    mem=net.adapt(trace if c else trace[:1],probe if c else probe[:0])
                    np.testing.assert_allclose(forecast(mem,observe(live)[None],opts)[0],pred[c,i,k],atol=2e-5,rtol=5e-4)
                    for fi,rule in enumerate(RULES):
                        ids=panel["rule"]==fi
                        strong=ids&(true_sign!=0)
                        chosen_sign=np.sign(angles[row,choices[c,:,0]])
                        conditions.append(dict(kind=kind,repeat=rep,source=source,method=method,rule=rule,steps=8*c,
                            reach_mm=dist[c,ids].mean(),load_mm=load_dist[c,ids].mean(),hit_pct=100*np.mean(dist[c,ids]<=10),
                            predict_mm=err[c,ids].mean(),first_direction_agreement=100*np.mean(chosen_sign[strong]==true_sign[strong]),
                            direction_denominator=int(strong.sum()),cases=int(ids.sum())))
                audits+=1
    save_csv(ROOT/"condition_means.csv",conditions)
    return conditions,audits

def summary(rows,selected):
    data={}
    for kind in selected:
        def values(rep,rule,src,method,ctx):
            return next(r for r in rows if (r["kind"],r["repeat"],r["rule"],r["source"],r["method"],r["steps"])==(kind,rep,rule,src,method,ctx))
        result={}
        for test in (*RULES,"both"):
            families=RULES if test=="both" else (test,)
            models={}
            for method in ("supervised","grbal"):
                for src in ("matching","opposite","shuffled"):
                    records={c:[values(rep,rule,rule if src=="matching" else ("reverse" if rule=="direct" else "direct") if src=="opposite" else "shuffled",method,c)
                                for rep in REPS for rule in families] for c in (0,8)}
                    stats={}
                    for c in (0,8):
                        stats[str(c)]={k:mean(r[k] for r in records[c]) for k in ("reach_mm","load_mm","predict_mm","hit_pct","first_direction_agreement")}
                    stats["by_repeat"]=[mean(r["reach_mm"] for r in records[8] if r["repeat"]==rep) for rep in REPS]
                    models[method+"_"+src]=stats
            def diff(src):return np.array(models["supervised_"+src]["by_repeat"])-models["grbal_"+src]["by_repeat"]
            advantage=diff("matching");shuffled=diff("shuffled")
            structure=advantage-shuffled
            matched_vs_shuffle=models["grbal_shuffled"]["8"]["reach_mm"]-models["grbal_matching"]["8"]["reach_mm"]
            passed=bool(advantage.mean()>=1 and sum(advantage>0)>=4)
            result[test]=dict(models=models,advantage_mm=advantage.mean(),repeats=advantage.tolist(),positive_repeats=int(sum(advantage>0)),
                              shuffled_advantage_mm=shuffled.mean(),interaction_mm=structure.mean(),interaction_repeats=structure.tolist(),matched_vs_shuffle_mm=matched_vs_shuffle,
                              practical=passed,structural=bool(passed and structure.mean()>0 and matched_vs_shuffle>0))
        data[kind]=result
    return data
def paired_signs(selected):
    out={}
    for kind in selected:
        counts={m:0 for m in ("supervised","grbal")}; number=0;total=0
        for rep in REPS:
            base=ROOT/"runs"/kind/f"r{rep}";p=read(base/"test.npz")
            a=p["angles"][:,0];goal=p["goal"];truth=p["truth"]
            best=np.linalg.norm(truth-goal[:,None,:],axis=-1).argmin(1)
            ref=np.sign(a[np.arange(len(a)),best]).reshape(-1,2)
            np.testing.assert_array_equal(p["x"][::2],p["x"][1::2])
            split=ref[:,0]*ref[:,1]<0
            number+=int(split.sum());total+=len(split)
            for method in counts:
                signs=[]
                for j,rule in enumerate(RULES):
                    with np.load(base/f"{rule}_{method}"/"outcomes.npz") as z:
                        pick=z["choices"][1,j::2,0]
                    signs.append(np.sign(a[np.arange(j,len(a),2),pick]))
                counts[method]+=int(np.sum(split & np.all(np.array(signs).T==ref,axis=1)))
        out[kind]=dict(total_pairs=total,different_optimal_sign_pairs=number,both_correct=counts)
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    audit_screen()
    selected=json.loads((ROOT/"screen.json").read_text())["selected"]
    rows,audits=get_rows(selected)
    result=summary(rows,selected)
    (ROOT/"summary.json").write_text(json.dumps(dict(audited_fits=audits,verified_choices=audits*96*DECISIONS*2,comparisons=result,first_correction=paired_signs(selected)),indent=2,allow_nan=False))
    for k,r in result.items():
        print(k,[(f,round(r[f]["advantage_mm"],2),r[f]["positive_repeats"],round(r[f]["interaction_mm"],2),r[f]["structural"]) for f in ("both",*RULES)],flush=True)

