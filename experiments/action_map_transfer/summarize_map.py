"""Paired seed-level summaries and independent replay checks for the action-map study."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (101, 202, 303, 404, 505)
FAMILIES = ("direct", "reverse")
ARCHES = ("graph", "map")
METHODS = ("supervised", "grbal")
STEPS = 51
TARGET_MM = 10.0
# Two-sided 95% Student t critical value, with five independently paired repeats.
T4 = 2.7764451051977987
METRICS = ("reach_mm", "predict_mm", "hit_pct")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def audit_shape(data, expected, label):
    for key, shape in expected.items():
        require(data[key].shape == shape, f"{label}: {key} has shape {data[key].shape}, expected {shape}")
        require(np.isfinite(data[key]).all(), f"{label}: nonfinite {key}")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf8")
    tmp.replace(path)


def write_rows(path, rows):
    require(bool(rows), f"No rows for {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def pair_indices(panel):
    """Index physically matched direct/reverse twins in a deterministic order."""
    keys = {}
    for i, (block, strength, rule) in enumerate(zip(panel["block"], panel["strength_id"], panel["rule"])):
        pair = keys.setdefault((int(block), int(strength)), {})
        require(int(rule) not in pair, "Duplicated trial in paired test panel")
        pair[int(rule)] = i
    require(len(keys)==16 and all(set(pair)=={0,1} for pair in keys.values()), "16 complete twin pairs required")
    a,b = np.asarray([[keys[k][0], keys[k][1]] for k in sorted(keys)]).T
    for key in ("x","init","rest","trace","probe","goal","angles","amps","standard_cmd","standard_neutral"):
        np.testing.assert_allclose(panel[key][a], panel[key][b], rtol=0, atol=1e-11, err_msg=f"Twin {key}")
    np.testing.assert_allclose(panel["y"][a],panel["x"][a],rtol=0,atol=1e-12)
    np.testing.assert_allclose(panel["y"][b],-panel["x"][b],rtol=0,atol=1e-12)
    return a,b


def check_training_logs(folder):
    def read(name):
        with (folder/name).open(newline="") as f:
            return list(csv.DictReader(f))
    batches, validation = read("history.csv"), read("validation.csv")
    require([int(r["update"]) for r in batches] == list(range(1,2401)), "Incomplete batch history")
    require([int(r["update"]) for r in validation] == list(range(0,2401,400)), "Incomplete fixed validation history")
    for rows, names in [(batches,("objective_nmse","query_theta_nmse","query_prime_nmse")),
                        (validation,("query_theta_nmse","query_prime_nmse","query_no_evidence_nmse"))]:
        for key in names:
            values = np.array([float(r[key]) for r in rows])
            require(np.isfinite(values).all() and np.min(values)>=0, f"{folder} invalid {key}")


def tip_from_state(state):
    # The 36 cm planar arm has three links of length 0.12 m, angles relative to the parent.
    theta = np.cumsum(state[...,1:4], axis=-1)
    return .12*np.stack((np.cos(theta).sum(-1),np.sin(theta).sum(-1)),axis=-1)


def check_run(record, panel, twins, label):
    n = len(panel["rule"])
    audit_shape(record, dict(states=(STEPS,n,13,11),commands=(STEPS,n,12,3),choices=(STEPS,n,12),
                             first_pool=(STEPS,n,32,2),paths=(6,n,97,2),standard_predictions=(2,n,2),
                             standard_off=(n,2)), label)
    states,commands,choices = (record[k] for k in ("states","commands","choices"))
    require(np.issubdtype(choices.dtype,np.integer) and choices.min()>=0 and choices.max()<32,"Candidate choice bounds")
    np.testing.assert_allclose(states[:,:,0],np.broadcast_to(panel["rest"],states[:,:,0].shape),rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.diff(states[...,0],axis=2),.16,rtol=0,atol=1e-9)
    np.testing.assert_allclose(record["paths"][:,:,::8],tip_from_state(states[:6]),rtol=1e-5,atol=1e-7)
    # The panel's candidates and initial state are identical for direct/reverse twins.
    direct,reverse=twins
    for key in ("standard_predictions","first_pool"):
        if key=="standard_predictions":
            lhs,rhs=record[key][:,direct],record[key][:,reverse]
        else:
            lhs,rhs=record[key][:2,direct],record[key][:2,reverse]
        np.testing.assert_allclose(lhs,rhs,rtol=1e-5,atol=1e-7,err_msg=f"Twin {key} before feedback")
    np.testing.assert_allclose(record["standard_off"][direct],record["standard_off"][reverse],rtol=1e-5,atol=1e-7)
    d=np.linalg.norm(record["first_pool"]-panel["goal"][:,None],axis=-1)
    # Some implementations rank in float64 before casting archived candidate positions to float32.
    selected=np.take_along_axis(d,choices[:,:,0,None],axis=-1)[...,0]
    excess=selected-d.min(axis=-1)
    require(float(excess.max())<1e-7,"First action does not minimize stored forecast distance")
    return float(excess.max())


def replay_physics(record,panel,kind,index):
    """Replay the first and a later decision in two different attempts of an archived case."""
    from worlds import World, options
    w=World(kind,panel["x"][index],panel["y"][index],panel["init"][index,4:6])
    worst=0.0
    for t,k in ((1,0),(5,4),(50,11)):
        state=record["states"][t,index,k]
        command=record["commands"][t,index,k]
        opts=options(state[None],panel["goal"][index:index+1],
                     panel["angles"][index:index+1,k],panel["amps"][index:index+1,k])
        expected=opts[0,record["choices"][t,index,k]]
        np.testing.assert_allclose(command,expected,atol=1e-8,rtol=1e-6)
        actual=w.move(state,command[None])[0,-1]
        target=record["states"][t,index,k+1]
        np.testing.assert_allclose(actual,target,atol=1e-7,rtol=1e-5)
        worst=max(worst,float(np.max(np.abs(actual-target))))
    return worst


def replay_predictions(root,folder,record,panel,kind,index):
    """Regenerate one entire eight-case batch through all 51 attempts using archived commands as evidence."""
    import torch
    from learner import load_model,FIRST_RATE,LATER_RATE,prepare,read_sequences,validate
    from evaluate_map import adapt,forecasts
    from worlds import World,moves,observe,options
    torch.set_num_threads(1)
    model=load_model(folder/"step2400.pt")
    start=8*(index//8)
    ix=slice(start,start+8)
    cases=range(ix.start,ix.stop)
    worlds=[World(kind,panel["x"][i],panel["y"][i],panel["init"][i,4:6]) for i in cases]
    initial=panel["rest"][ix]
    pool=options(initial,panel["goal"][ix],panel["angles"][ix,0],panel["amps"][ix,0])
    cue=model.evidence(panel["trace"][ix],panel["probe"][ix])
    theta=tuple(p.detach() for p in model.initial(len(cases)))
    largest=0.
    for t in range(STEPS):
        if t==1:
            theta=adapt(model,theta,panel["trace"][ix],panel["probe"][ix],FIRST_RATE)
        elif t>=2:
            prior=record["commands"][t-1,ix,0]
            # Rebuild the prior update batch from independent simulator calls on the decision state.
            trajectory=moves(worlds,initial,prior)
            observed=observe(np.concatenate((initial[:,None],trajectory),axis=1))
            theta=adapt(model,theta,observed,np.repeat(prior[:,None],8,axis=1),LATER_RATE,evidence=cue)
        context=cue if t else None
        first=forecasts(model,theta,context,observe(initial),pool)
        expected=record["first_pool"][t,ix]
        np.testing.assert_allclose(first,expected,rtol=0,atol=1e-6,err_msg=f"Forecast replay {folder.name}, attempt {t}")
        largest=max(largest,float(np.max(np.abs(first-expected))))
        if t<2:
            cmd=panel["standard_cmd"][ix,None]
            standard=forecasts(model,theta,context,observe(initial),cmd)[:,0]
            np.testing.assert_allclose(standard,record["standard_predictions"][t,ix],rtol=0,atol=1e-6)
            if t==1:
                off=forecasts(model,theta,None,observe(initial),cmd)[:,0]
                np.testing.assert_allclose(off,record["standard_off"][ix],rtol=0,atol=1e-6)
    family=folder.name.split("_")[0]
    validation=read_sequences(folder.parent/f"{family}_val.npz")
    prepared=prepare(model,validation)
    actual=validate(model,prepared)
    with (folder/"validation.csv").open(newline="") as f:
        final=list(csv.DictReader(f))[-1]
    expected=[float(final[k]) for k in ("query_theta_nmse","query_prime_nmse","query_no_evidence_nmse")]
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-7,err_msg=f"Final validation {folder.name}")
    return largest


def score_metrics(record,panel):
    end=tip_from_state(record["states"][:,:,-1])
    distance=1000*np.linalg.norm(end-panel["goal"], axis=-1)
    predicted=1000*np.linalg.norm(record["first_pool"][:,:,1:]-panel["truth"][:,1:],axis=-1).mean(-1)
    return {"reach_mm":distance,"predict_mm":predicted,"hit_pct":100.*(distance<=TARGET_MM)}


def seed_stats(seed_array):
    """Intervals use independent repeats, not the nested cases or adaptation updates."""
    a=np.asarray(seed_array,dtype=float)
    require(len(a)==len(SEEDS) and np.isfinite(a).all(),"Invalid seed-sample estimate")
    mu=a.mean(axis=0)
    se=a.std(axis=0,ddof=1)/np.sqrt(len(a))
    return {"mean":mu.tolist(),"ci95":np.stack((mu-T4*se,mu+T4*se),axis=0).tolist(),"seeds":a.tolist()}


def periods(curve):
    return dict(zero=curve[0],one=curve[1],early=np.mean(curve[1:11]),late=np.mean(curve[11:51]),
                final=curve[50],one_minus_zero=curve[1]-curve[0])


def attainment(hits):
    """First successful adapted reach. Nonattainers contribute 50 to capped time and are flagged."""
    event=hits[1:]>0
    found=event.any(axis=0)
    first=np.where(found,event.argmax(axis=0)+1,50)
    return float(first.mean()),float(100*np.mean(~found))


def condition_tag(history,arch,method,rule):
    return dict(history=history,arch=arch,method=method,rule=rule)


def crossover_rows(seed_curves):
    """Difference in differences with each comparison paired in seed and test world."""
    rows=[]
    def record(name, tags, metric, period, values):
        rows.append(dict(name=name,**tags,metric=metric,period=period,**seed_stats(values)))
    for metric in METRICS:
        # Positive contrasts mean higher success or lower error on matching worlds.
        better=1 if metric=="hit_pct" else -1
        for period in ("zero","one","early","late","final"):
            vals={cell:np.asarray([periods(v[metric])[period] for v in records])
                  for cell,records in seed_curves.items()}
            benefits={}
            for arch,method in itertools.product(ARCHES,METHODS):
                simple=[]
                for i,rule in enumerate(FAMILIES):
                    other=FAMILIES[1-i]
                    match=vals[rule,arch,method,rule]
                    mismatch=vals[other,arch,method,rule]
                    benefit=better*(match-mismatch)
                    record("match_simple",condition_tag("both",arch,method,rule),metric,period,benefit)
                    simple.append(benefit)
                benefits[arch,method]=(simple[0]+simple[1])/2
                record("match_mean",condition_tag("both",arch,method,"both"),metric,period,benefits[arch,method])
            for method in METHODS:
                record("map_match_interaction",condition_tag("both","map_minus_graph",method,"both"),metric,period,
                       benefits["map",method]-benefits["graph",method])
                for history,rule in itertools.product(FAMILIES,FAMILIES):
                    record("map_advantage",condition_tag(history,"map_minus_graph",method,rule),metric,period,
                           better*(vals[history,"map",method,rule]-vals[history,"graph",method,rule]))
                match_map_gain=np.mean([better*(vals[f,"map",method,f]-vals[f,"graph",method,f]) for f in FAMILIES],axis=0)
                record("map_advantage_matched",condition_tag("matched","map_minus_graph",method,"both"),
                       metric,period,match_map_gain)
            for arch in ARCHES:
                record("grbal_match_interaction",condition_tag("both",arch,"grbal_minus_supervised","both"),metric,period,
                       benefits[arch,"grbal"]-benefits[arch,"supervised"])
            record("map_grbal_match_interaction",condition_tag("both","map_minus_graph","grbal_minus_supervised","both"),
                   metric,period,(benefits["map","grbal"]-benefits["graph","grbal"])-
                                 (benefits["map","supervised"]-benefits["graph","supervised"]))
    return rows


def trajectory_covariance(record,panel,rule):
    """Descriptive endpoint covariance across worlds within sign/seed/attempt, real goal-centered mm."""
    rule_mask=panel["rule"]==FAMILIES.index(rule)
    initial=tip_from_state(panel["rest"])
    goalvec=panel["goal"]-initial
    along=goalvec/np.linalg.norm(goalvec,axis=-1,keepdims=True)
    across=np.column_stack((along[:,1],-along[:,0]))
    offsets=1000*(tip_from_state(record["states"][:,:,-1])-panel["goal"])
    frame=np.stack(((offsets*across).sum(-1),(offsets*along).sum(-1)),axis=-1)
    rows=[]
    for sign in (-1,1):
        mask=rule_mask&(np.sign(panel["x"])==sign)
        require(mask.sum()==8,"Unexpected case count per rule and signed strength")
        for parity in ("all","even","odd"):
            subset = mask if parity=="all" else mask&(panel["block"]%2==int(parity=="odd"))
            for t in (0,1,2,3,4,5,10,50):
                # Dispersion among physical cases within one independently trained repeat.
                points=frame[t,subset]
                rows.append(dict(sign=sign,step=t,parity=parity,cases=len(points),mean_xy_mm=points.mean(0).tolist(),
                                 covariance_mm2=np.cov(points,rowvar=False,ddof=1).tolist()))
    return rows


def standardized_contrasts(panel,twins,query_axis,predictions):
    """Family and strength effects on the same input, controlling nominal arm mechanics."""
    direct,reverse=twins
    neutral=panel["standard_neutral"][direct,query_axis]
    truth=np.stack([panel["standard_truth"][ids,query_axis]-neutral for ids in (direct,reverse)])*1000
    delta_true=truth[0]-truth[1]
    strength=panel["x"][direct]
    block=panel["block"][direct]
    summaries=[]
    individual=[]
    for arch,method in itertools.product(ARCHES,METHODS):
        for stage in ("zero","one","off"):
            # Each model sees the same initial state and cue in a matched pair, so its
            # prediction is independent of which twin's truth we choose for scoring.
            estimates=[]
            for history in FAMILIES:
                value=predictions[history,arch,method][stage][direct,query_axis]
                estimates.append(1000*(value-neutral))
            estimates=np.stack(estimates)
            delta=estimates[0]-estimates[1]
            signed_error=delta-delta_true
            for i in range(len(direct)):
                individual.append(dict(arch=arch,method=method,stage=stage,block=int(block[i]),
                    strength_id=int(panel["strength_id"][direct[i]]),x=float(strength[i]),
                    pred_direct_mm=float(estimates[0,i]),pred_reverse_mm=float(estimates[1,i]),
                    true_direct_mm=float(truth[0,i]),true_reverse_mm=float(truth[1,i]),
                    contrast_mm=float(delta[i]),true_contrast_mm=float(delta_true[i])))
            for sign in (-1,0,1):
                keep=np.ones(len(direct),dtype=bool) if sign==0 else np.sign(strength)==sign
                valid=keep & (abs(delta_true)>1e-8)
                row=dict(arch=arch,method=method,stage=stage,sign=sign,cases=int(keep.sum()),
                    contrast_mm=float(np.mean(delta[keep])),true_contrast_mm=float(np.mean(delta_true[keep])),
                    contrast_mae_mm=float(np.mean(abs(signed_error[keep]))),
                    matched_mae_mm=float(np.mean(abs(estimates[:,keep]-truth[:,keep]))),
                    opposite_mae_mm=float(np.mean(abs(estimates[:,keep]-truth[::-1,keep]))),
                    n_nonzero_truth=int(valid.sum()))
                row["direction_agreement_pct"]=float(100*np.mean(np.sign(delta[valid])==np.sign(delta_true[valid]))) if valid.any() else None
                summaries.append(row)
            # Within-block difference across signs cancels a constant history offset;
            # compare the estimated interaction to the simulator-defined interaction.
            block_est=[]; block_truth=[]
            for b in sorted(set(block)):
                pos=(block==b)&(strength>0); neg=(block==b)&(strength<0)
                block_est.append(delta[pos].mean()-delta[neg].mean())
                block_truth.append(delta_true[pos].mean()-delta_true[neg].mean())
            de,dt=np.array(block_est),np.array(block_truth)
            valid=np.abs(dt)>1e-8
            summaries.append(dict(arch=arch,method=method,stage=stage,sign="positive_minus_negative",
                cases=len(de),contrast_mm=float(de.mean()),true_contrast_mm=float(dt.mean()),
                contrast_mae_mm=float(np.mean(abs(de-dt))),
                n_nonzero_truth=int(valid.sum()),
                direction_agreement_pct=float(100*np.mean(np.sign(dt[valid])==np.sign(de[valid]))) if valid.any() else None))
    return summaries,individual


def assemble_cells(seed_curves):
    cells=[]
    for tags,records in seed_curves.items():
        curves={k:seed_stats([r[k] for r in records]) for k in METRICS}
        summaries={p:{k:seed_stats([periods(r[k])[p] for r in records]) for k in METRICS}
                   for p in ("zero","one","early","late","final","one_minus_zero")}
        speed={k:seed_stats([r[k] for r in records]) for k in ("capped_first_hit_step","never_hit_pct")}
        cells.append(dict(**condition_tag(*tags),curves=curves,**summaries,speed=speed))
    return cells


def aggregate_signed(records):
    groups={}
    for r in records:
        groups.setdefault((r["arch"],r["method"],r["stage"],r["sign"]),[]).append(r)
    rows=[]
    for (arch,method,stage,sign),g in groups.items():
        row=dict(arch=arch,method=method,stage=stage,sign=sign,cases_per_seed=[r["cases"] for r in g],
                 nonzero_truth_per_seed=[r["n_nonzero_truth"] for r in g])
        for k in ("contrast_mm","true_contrast_mm","contrast_mae_mm","matched_mae_mm","opposite_mae_mm","direction_agreement_pct"):
            if all(k in r and r[k] is not None for r in g):
                row[k]=seed_stats([r[k] for r in g])
        rows.append(row)
    return rows


def check_source_panels(base,panel):
    grids=[]
    for split,n in (("train",1024),("val",64)):
        first,second=(read_npz(base/f"{h}_{split}.npz") for h in FAMILIES)
        required=dict(lower=(n,9,6),upper=(n,9,6),probe=(n,8,3),query=(n,8,3),xs=(32,),ys=(32,),world=(n,))
        for obj in (first,second):
            audit_shape(obj,required,f"{base} {split}")
            np.testing.assert_array_equal(np.bincount(obj["world"],minlength=32),np.repeat(n//32,32))
        for k in ("lower","probe","xs","world"):
            np.testing.assert_array_equal(first[k],second[k],err_msg=f"Family mismatch for {split} {k}")
        np.testing.assert_array_equal(first["xs"],first["ys"])
        np.testing.assert_array_equal(second["xs"],-second["ys"])
        grids.append(np.unique(first["xs"]))
    for a,b in itertools.combinations([*grids,np.unique(panel["x"])],2):
        require(not np.intersect1d(a,b).size, "Identical coefficients across data splits")
    return grids


def check_query_ground_truth(panel,kind):
    from worlds import World,observe,moves,options
    for i in range(len(panel["rule"])):
        initial=panel["init"][i]
        actual=World(kind,panel["x"][i],panel["y"][i],initial[4:6])
        neutral=World(kind,panel["x"][i],0.0,initial[4:6])
        neutral_path=moves([neutral],initial,panel["probe"][i,:1])
        diagnostic=observe(np.concatenate((initial[None,None],neutral_path),axis=1))[0]
        np.testing.assert_allclose(diagnostic,panel["trace"][i],atol=1e-10,rtol=1e-9)
        start=panel["rest"][i]
        cmd=panel["standard_cmd"][i,None]
        for w,key in ((actual,"standard_truth"),(neutral,"standard_neutral")):
            endpoint=tip_from_state(w.move(start,cmd)[0,-1])
            np.testing.assert_allclose(endpoint,panel[key][i],atol=1e-9,rtol=1e-9)
        pool=options(start[None],panel["goal"][i:i+1],panel["angles"][i,0:1],panel["amps"][i,0:1])[0]
        np.testing.assert_allclose(tip_from_state(actual.move(start,pool)[:,-1]),panel["truth"][i],atol=1e-9,rtol=1e-9)


def aggregate_paths(path_records):
    grouped={}
    for r in path_records:
        key=tuple(r[k] for k in ("history","arch","method","rule","sign","step","parity"))
        grouped.setdefault(key,[]).append(r)
    rows=[]
    for (history,arch,method,rule,sign,step,parity),records in grouped.items():
        loc=np.array([r["mean_xy_mm"] for r in records])
        cov=np.array([r["covariance_mm2"] for r in records])
        rows.append(dict(**condition_tag(history,arch,method,rule),sign=sign,step=step,parity=parity,
                         cases_per_seed=records[0]["cases"],center=seed_stats(loc),
                         within_seed_covariance_mm2=cov.mean(axis=0).tolist(),
                         per_seed_covariance_mm2=cov.tolist(),
                         covariance_seed_means_mm2=np.cov(loc,rowvar=False,ddof=1).tolist()))
    return rows


def edge_comparisons(records):
    """Positive reduction in signed contrast error produced by the first update or direct edge."""
    keyed={(r["arch"],r["method"],r["stage"],r["sign"],r["repeat"]):r for r in records}
    rows=[]
    for arch,method,before,sign in itertools.product(ARCHES,METHODS,("zero","off"),(-1,0,1,"positive_minus_negative")):
        gain=[keyed[arch,method,before,sign,rep]["contrast_mae_mm"]-
              keyed[arch,method,"one",sign,rep]["contrast_mae_mm"] for rep in SEEDS]
        rows.append(dict(arch=arch,method=method,reference=before,sign=sign,**seed_stats(gain)))
    return rows


def summarize(root):
    screen_path=root/"screen.json"
    screen=json.loads(screen_path.read_text(encoding="utf8"))
    kind=screen["selected"]
    require(kind in ("direction","spring","inertia"),"No mechanism passed physical screening")
    require(screen["protocol_sha256"]==sha256(root/"PROTOCOL.md"),"Protocol differs from locked screen")
    axes=screen["query_axis"]
    require(axes in (0,1), "Query axis must be 0 or 1")
    cells={}; signed=[]; signed_cases=[]; paths=[]
    seed_rows=[]; world_rows=[]; audit_rows=[]
    for rep in SEEDS:
        base=root/"runs"/f"r{rep}"
        panel_path=base/"test.npz"
        panel=read_npz(panel_path)
        audit_shape(panel,dict(init=(32,11),rest=(32,11),trace=(32,9,6),probe=(32,8,3),goal=(32,2),
                               standard_truth=(32,2),standard_neutral=(32,2),standard_cmd=(32,3),
                               angles=(32,12,32),amps=(32,12,32),truth=(32,32,2)),"test panel")
        twins=pair_indices(panel)
        check_source_panels(base,panel)
        check_query_ground_truth(panel,kind)
        basehash=sha256(panel_path)
        predictions={}; episodes_ref=None
        for history,arch,method in itertools.product(FAMILIES,ARCHES,METHODS):
            folder=base/f"{history}_{arch}_{method}"
            raw=read_npz(folder/"results.npz")
            for key,path in (("checkpoint",folder/"step2400.pt"),("panel",panel_path),("screen",screen_path),
                             ("learning",root/"learner.py"),("evaluation",root/"evaluate_map.py")):
                require(raw[key].item()==sha256(path),f"Archived input changed: {folder} {key}")
            label=f"{folder.name}, {rep}"
            check_training_logs(folder)
            with (folder/"history.csv").open(newline="") as sf:
                episodes=[row["episodes"] for row in csv.DictReader(sf)]
            if episodes_ref is None: episodes_ref=episodes
            else: require(episodes_ref==episodes, f"Unpaired batch draws: {folder}")
            rank=check_run(raw,panel,twins,label)
            pred=raw["all_predictions"]
            audit_shape(raw,{"all_predictions":(51,32,12,32,2)},label)
            np.testing.assert_array_equal(raw["first_pool"],pred[:,:,0])
            d=np.linalg.norm(pred-panel["goal"][:,None,None],axis=-1)
            np.testing.assert_array_equal(raw["choices"],d.argmin(axis=-1))
            if arch=="graph":
                np.testing.assert_array_equal(raw["standard_predictions"][1],raw["standard_off"])
            index=(rep+len(history)+len(arch)+len(method))%32
            residual=replay_physics(raw,panel,kind,index)
            forecast_error=replay_predictions(root,folder,raw,panel,kind,index)
            predictions[history,arch,method]={"zero":raw["standard_predictions"][0],
                                             "one":raw["standard_predictions"][1],"off":raw["standard_off"]}
            scores=score_metrics(raw,panel)
            for i,rule in enumerate(FAMILIES):
                mask=panel["rule"]==i
                tag=condition_tag(history,arch,method,rule)
                curves={k:v[:,mask].mean(1) for k,v in scores.items()}
                capped,never=attainment(scores["hit_pct"][:,mask])
                curves.update(capped_first_hit_step=capped,never_hit_pct=never)
                cells.setdefault((history,arch,method,rule),[]).append(curves)
                row=dict(repeat=rep,**tag,cases=int(mask.sum()),capped_first_hit_step=capped,never_hit_pct=never)
                for k in METRICS:
                    row.update({f"{p}_{k}":float(x) for p,x in periods(curves[k]).items()})
                seed_rows.append(row)
                for case in np.flatnonzero(mask):
                    case_row=dict(repeat=rep,**tag,case=int(case),block=int(panel["block"][case]),
                                  strength_id=int(panel["strength_id"][case]),x=float(panel["x"][case]))
                    for k in METRICS:
                        case_row.update({f"{p}_{k}":float(x) for p,x in periods(scores[k][:,case]).items()})
                    world_rows.append(case_row)
                paths.extend(dict(repeat=rep,**tag,**x) for x in trajectory_covariance(raw,panel,rule))
            audit_rows.append(dict(repeat=rep,history=history,arch=arch,method=method,panel_sha256=basehash,
                                   fit_sha256=raw["checkpoint"].item(),archive_sha256=sha256(folder/"results.npz"),
                                   all_ranked_actions=int(raw["choices"].size),simulated_case=index,
                                   replay_max_abs_state_error=residual,first_rank_excess_m=rank,replay_max_forecast_error_m=forecast_error))
        per_seed,per_pair=standardized_contrasts(panel,twins,axes,predictions)
        signed.extend(dict(repeat=rep,**r) for r in per_seed)
        signed_cases.extend(dict(repeat=rep,**r) for r in per_pair)
        print(f"Verified and summarized repeat {rep}",flush=True)
    summary=dict(schema=1,reps=SEEDS,mechanism=kind,query_axis=axes,
                 primary="Equal-weight per-case mean final distance in mm over adapted attempts 1 through 10",
                 ci="Pointwise paired Student t interval across five independent training/test repeats; descriptive and unadjusted for multiplicity",
                 contrast_orientation="Positive means lower errors or higher goal success for the named advantage. Direct and reverse are training/test families.",
                 capped_time="First adapted attempt with final distance <=10 mm; cap at 50 and separately report fraction never successful.",
                 trajectory_covariance="Endpoints in lateral/forward goal-centered coordinates, mm. Within-repeat covariance describes variation across held-out cases at a fixed step; between-repeat covariance describes variation of means.",
                 signed_definition="Direct-history minus reverse-history predicted standardized endpoint, compared to true direct minus reverse. Step-0 and off are fixed-weight/no-first-evidence and direct map-path ablations as recorded; off retains the actual gradient update.",
                 cells=assemble_cells(cells),contrasts=crossover_rows(cells),signed=aggregate_signed(signed),
                 signed_mae_reduction=edge_comparisons(signed),paths=aggregate_paths(paths),audit=dict(complete_fits=len(audit_rows),hash_verified=True,
                        checked_rankings=sum(r["all_ranked_actions"] for r in audit_rows),
                        replay_checks=3*len(audit_rows),fresh_test_cases=32*len(SEEDS),twin_pairs=16*len(SEEDS),
                        verified_validation_checkpoints=len(audit_rows),all_attempt_forecast_replay_cases=8*len(audit_rows),
                        max_abs_forecast_replay_error_m=max(r["replay_max_forecast_error_m"] for r in audit_rows),
                        max_abs_replay_state_error=max(r["replay_max_abs_state_error"] for r in audit_rows)))
    write_rows(root/"seed_summary.csv",seed_rows)
    write_rows(root/"case_summary.csv",world_rows)
    write_rows(root/"signed_transfer_cases.csv",signed_cases)
    write_rows(root/"audit.csv",audit_rows)
    save_json(root/"summary.json",summary)
    print(json.dumps(summary["audit"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT.parent/"physical_rule_screen"))
    summarize(args.root.resolve())
