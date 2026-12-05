"""Feasibility of learning across Cartesian brakes on the physical gripper."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from physics import BrakeArm, jacobian, tip, development_checks

ROOT = Path(__file__).resolve().parent
SEEDS = {"development":190171, "confirmation":490813}
PRIOR = .2 + 2.6*(np.arange(12)+.5)/12


def initial_pose(rng, mirror):
    # Same regular three-link pose distribution as the earlier direction screen.
    x,y = rng.uniform(.12,.17),rng.uniform(.16,.19)
    bend = -np.arccos((np.hypot(x,y)/.12-1)/2)
    q = np.array([np.arctan2(y,x)-bend,bend,bend])
    if mirror:
        q *= -1
        q[0] += np.pi
    return q


def pulses(q, angles, amplitudes, gear):
    direction = np.column_stack((np.sin(angles),np.cos(angles)))
    normalized = (direction @ jacobian(q)) / gear
    force = amplitudes / np.max(np.abs(normalized),axis=1)
    motor = np.repeat((normalized*force[:,None])[:,None,:],8,axis=1)
    return motor,direction*force[:,None]


def block(spec):
    phase,k=spec
    rng=np.random.default_rng([SEEDS[phase],k])
    q=initial_pose(rng,bool(k%2))
    arm=BrakeArm(q)
    probe,_=pulses(q,np.array([np.pi/2]),np.array([.70]),arm.actuator_gear)
    lo=rng.uniform([.2,.85],[.85,1.5])
    xs=np.r_[lo,3-lo]
    angles=np.r_[0,np.deg2rad(-60+120*(rng.permutation(127)+rng.random(127))/127)]
    amplitudes=np.r_[0,(rng.permutation(127)+rng.random(127))/127]
    rows=[]
    raw=dict(xs=xs,q=q,probe=probe[0],prior_y=PRIOR)
    for j,x in enumerate(xs):
        trace,release=arm.probe(x,probe[0])
        def fit_loss(b):
            trial,_=arm.probe(b,probe[0])
            return np.mean((trial[1:,3:]-trace[1:,3:])**2)
        fit=minimize_scalar(fit_loss,bounds=(.15,2.85),method="bounded",options={"xatol":1e-8})
        if not fit.success: raise RuntimeError(fit.message)
        xhat=fit.x
        pool,forces=pulses(release[1:4],angles,amplitudes,arm.actuator_gear)
        goal=arm.release_tip(release)+[0,.035]
        assert np.linalg.norm(goal)<.36 and trace.shape==(9,6)
        def dist(xy): return np.linalg.norm(xy-goal,axis=-1)*100
        prior_xy=np.stack([arm.reach(xhat,b,release,pool) for b in PRIOR])
        blind=dist(prior_xy).mean(0).argmin()
        truth=np.stack([arm.reach(x,y,release,pool) for y in xs])
        rules=[arm.reach(xhat,b,release,pool) for b in (xhat,3-xhat)]
        for key,value in dict(trace=trace,release=release,goal=goal,pool=pool,forces=forces,
                              truth=truth,rules=rules,prior_xy=prior_xy).items():
            raw[f"{key}_{j}"]=value
        for family,indices,rule in (("together",[j],0),("opposite",[(j+2)%4],1),("independent",range(4),0)):
            chosen=dist(rules[rule]).argmin()
            for w in indices:
                xy=truth[w]
                d=dist(xy)
                exact=int(d.argmin())
                rows.append(dict(phase=phase,block=k,family=family,x_id=j,y_id=w,X=x,Y=xs[w],estimated_X=xhat,
                      baseline_choice=int(blind),rule_choice=int(chosen),exact_choice=exact,
                      baseline_cm=d[blind],rule_cm=d[chosen],exact_cm=d[exact],
                      baseline_force_N=forces[blind,1],rule_force_N=forces[chosen,1],
                      baseline_prediction_cm=100*np.linalg.norm(prior_xy.mean(0)[1:]-xy[1:],axis=1).mean(),
                      rule_prediction_cm=100*np.linalg.norm(rules[rule][1:]-xy[1:],axis=1).mean()))
    np.savez_compressed(ROOT/"records"/f"{phase}_{k:02}.npz",**raw)
    return rows,arm.max_attachment_error_m


def summarize(rows):
    result={}
    for name in ("together","opposite","independent"):
        g=[r for r in rows if r["family"]==name]
        av={k:float(np.mean([r[k] for r in g])) for k in ("baseline_cm","rule_cm","exact_cm","baseline_prediction_cm","rule_prediction_cm")}
        av["gain_cm"]=av["baseline_cm"]-av["rule_cm"]
        for method in ("baseline","rule"):
            av[method+"_hit_pct"]=100*np.mean([r[method+"_cm"]<=1 for r in g])
        result[name]=av
    linked=[r for r in rows if r["family"]!="independent"]
    lookup={(r["block"],r["x_id"],r["family"]):r for r in linked}
    blocks=sorted({r["block"] for r in linked})
    gains=np.array([np.mean([r["baseline_cm"]-r["rule_cm"] for r in linked if r["block"]==k]) for k in blocks])
    diffs=[]
    for k in blocks:
        for j in range(4):
            a,b=[lookup[k,j,f] for f in ("together","opposite")]
            diffs.append(np.sign(a["Y"]-b["Y"])*(a["rule_force_N"]-b["rule_force_N"]))
    diffs=np.array(diffs)
    ci=np.quantile(np.random.default_rng(19871).choice(gains,size=(10000,len(gains))).mean(1),[.025,.975])
    good=int(sum(gains>1e-8))
    passed=(gains.mean()>=.1 and good>=.75*len(blocks) and diffs.mean()>0 and
            all(result[f]["gain_cm"]>0 for f in ("together","opposite")))
    return dict(starts=len(blocks),pooled_gain_cm=gains.mean(),block_gains_cm=gains.tolist(),
                improved_starts=good,gain_ci_cm=ci.tolist(),force_difference_N=diffs.mean(),
                force_pairs_higher=int(sum(diffs>1e-10)),force_pairs_equal=int(sum(abs(diffs)<=1e-10)),
                force_pairs_lower=int(sum(diffs < -1e-10)),passes=bool(passed),families=result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    records=ROOT/"records"
    records.mkdir(exist_ok=True)
    if any(records.iterdir()):
        raise FileExistsError("Run requires an empty records directory")
    checks=development_checks()
    print("Verified brake physics",flush=True)
    all_rows=[]
    phases={}
    max_attachment=0.
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for phase,n in (("development",12),("confirmation",24)):
            rows=[]
            for group,err in executor.map(block,[(phase,k) for k in range(n)]):
                rows.extend(group)
                max_attachment=max(max_attachment,err)
            phases[phase]=summarize(rows)
            all_rows.extend(rows)
            print(phase,"complete",n,"starts",flush=True)
    with (ROOT/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0].keys()); w.writeheader(); w.writerows(all_rows)
    output=dict(phases=phases,physics_checks=checks,max_attachment_error_m=max_attachment,
                max_x_estimation_error=max(abs(r["X"]-r["estimated_X"]) for r in all_rows))
    (ROOT/"summary.json").write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
