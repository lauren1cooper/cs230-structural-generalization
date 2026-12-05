"""Physics-only selection and disjoint, paired source/validation/test datasets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "physical_rule_screen"))
from compare import (np, REPS, MECHANISMS, World, GEAR, DECISIONS, N, coefficients,
                     innovations, levels, moves, observe, options, packed, pool_at,
                     recording, right, sha, starts, tip)

SPLIT = {"screen": 951120, "train": 951121, "val": 951122, "test": 951123}
FAMILIES = ("direct", "reverse")


def world(kind, x, y, initial):
    return World(kind, x, y, initial[4:6])


def fixed_query(rest, goal):
    return options(rest[None], goal[None], np.zeros((1, 1)), np.full((1, 1), .70))[0, 0]


def oracle_reach(actual, estimate, rest, goal, angles, amps):
    state = rest.copy()
    chosen = []
    for k in range(DECISIONS):
        pool = options(state[None], goal[None], angles[k:k+1], amps[k:k+1])[0]
        paths = estimate.move(state, pool)
        best = np.linalg.norm(tip(paths[:, -1, 1:4]) - goal, axis=1).argmin()
        chosen.append(best)
        state = paths[best, -1] if actual is estimate else actual.move(state, pool[best:best+1])[0, -1]
    return 1000*np.linalg.norm(tip(state[1:4]) - goal), chosen


def screen_kind(kind):
    cue, query = (1, 0) if kind == "direction" else (0, 1)
    rows, spreads, gaps = [], [], []
    for block in range(6):
        rng = np.random.default_rng([SPLIT["screen"], block])
        init, rest, goal = starts(rng, bool(block % 2))
        motor = right(init[None, 1:4])
        standard = fixed_query(rest, goal)
        angles, amps = innovations(rng)
        cues = []
        for x in (-.8,-.3,.3,.8):
            endpoints, traces = [], []
            for rule, y in enumerate((x, -x)):
                diagnostic = world(kind, x, 0., init)
                trace = recording([diagnostic], init[None], motor)[0]
                traces.append(trace)
                real = world(kind, x, y, init)
                wrong = world(kind, x, -y, init)
                true_path = real.move(rest, standard[None])[0]
                endpoint = tip(true_path[-1, 1:4])
                endpoints.append(endpoint)
                correct_mm, picks = oracle_reach(real, real, rest, goal, angles, amps)
                opposite_mm, wrong_picks = oracle_reach(real, wrong, rest, goal, angles, amps)
                rows.append(dict(block=block, x=x, rule=rule, correct_mm=correct_mm,
                                 opposite_mm=opposite_mm, standard_xy=endpoint.tolist(),
                                 cue_xy=tip(trace[-1,:3]).tolist(), choices=np.asarray(picks).tolist(),
                                 wrong_choices=np.asarray(wrong_picks).tolist()))
            np.testing.assert_array_equal(traces[0],traces[1])
            cues.append(tip(traces[0][-1,:3])[cue])
            gaps.append(1000*abs(endpoints[0][query]-endpoints[1][query]))
        spreads.append(1000*abs(cues[3]-cues[0]))
    penalty=np.array([r["opposite_mm"]-r["correct_mm"] for r in rows])
    hits=[np.mean([r["correct_mm"]<=20 for r in rows if r["rule"]==law]) for law in (0,1)]
    spread=float(np.mean(spreads))
    gap=float(np.mean(gaps))
    return dict(cue_axis=cue, query_axis=query, cue_mm=spread, query_gap_mm=gap,
                wrong_cost_mm=float(penalty.mean()), largest_cost_mm=float(penalty.max()),
                correct_hit20=list(hits), correct_hit10=float(np.mean([r["correct_mm"]<=10 for r in rows])),
                eligible=bool(spread>=1 and gap>=.5 and min(hits)>=.5 and penalty.mean()>0 and penalty.max()>=1),
                cases=rows)


def screen():
    candidates={kind:screen_kind(kind) for kind in MECHANISMS}
    eligible=[kind for kind,v in candidates.items() if v["eligible"]]
    selected=max(eligible,key=lambda k:candidates[k]["query_gap_mm"]) if eligible else None
    result=dict(selected=selected,candidates=candidates,protocol_sha256=sha(HERE/"PROTOCOL.md"))
    if selected:
        result.update({k:candidates[selected][k] for k in ("cue_axis","query_axis")})
    (HERE/"screen.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:{a:b for a,b in v.items() if a!="cases"} for k,v in candidates.items()}),flush=True)
    print("Selected:", selected,flush=True)


def training(kind,rep,family,split):
    rng=np.random.default_rng([SPLIT[split],rep])
    xs,_=coefficients(rng)
    ys=xs if family=="direct" else -xs
    count=1024 if split=="train" else 64
    ids=rng.permutation(np.tile(np.arange(32),count//32))
    samples={key:[] for key in ("lower","upper","probe","query")}
    for start in range(0,count,16):
        idx=ids[start:start+16]
        init,rest,goal=map(np.stack,zip(*(starts(rng,bool(i%2)) for i in range(start,start+len(idx)))))
        actual=[world(kind,xs[i],ys[i],s) for i,s in zip(idx,init)]
        diagnostics=[world(kind,xs[i],0.,s) for i,s in zip(idx,init)]
        command=right(init[:,1:4])
        support=recording(diagnostics,init,command)
        state=rest.copy()
        for _ in range(int(rng.choice([0,0,1,2,4,6,8]))):
            angles=rng.uniform(-.85,.85,(len(idx),1))
            amps=rng.uniform(.1,.85,(len(idx),1))
            motor=options(state,goal,angles,amps)[:,0]
            state=moves(actual,state,motor)[:,-1]
        angle=rng.uniform(-np.deg2rad(65),np.deg2rad(65),(len(idx),1))
        amp=rng.random((len(idx),1))
        amp[rng.random(len(idx))<1/N]=0
        action=options(state,goal,angle,amp)[:,0]
        target=recording(actual,state,action)
        for key,value in zip(samples,(support,target,np.repeat(command[:,None],8,axis=1),np.repeat(action[:,None],8,axis=1))):
            samples[key].append(value)
    return dict(**{k:np.concatenate(v) for k,v in samples.items()},xs=xs,ys=ys,world=ids)


def test_panel(kind,rep):
    rows=[]
    for block in range(4):
        rng=np.random.default_rng([SPLIT["test"],rep,block])
        init,rest,goal=starts(rng,bool(block%2))
        angles,amps=innovations(rng)
        standard=fixed_query(rest,goal)
        probe=right(init[None,1:4])
        opts=options(rest[None],goal[None],angles[:1],amps[:1])[0]
        for strength_id,x in enumerate(levels(rng)):
            diagnostic=world(kind,x,0.,init)
            support=recording([diagnostic],init[None],probe)[0]
            neutral=tip(diagnostic.move(rest,standard[None])[0,-1,1:4])
            for rule,y in enumerate((x,-x)):
                actual=world(kind,x,y,init)
                truth=tip(actual.move(rest,opts)[:,-1,1:4])
                fixed=tip(actual.move(rest,standard[None])[0,-1,1:4])
                rows.append(dict(block=block,strength_id=strength_id,x=x,y=y,rule=rule,
                                 init=init,rest=rest,goal=goal,angles=angles,amps=amps,trace=support,
                                 probe=np.repeat(probe,8,axis=0),truth=truth,standard_cmd=standard,
                                 standard_truth=fixed,standard_neutral=neutral))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def generate(rep):
    kind=json.loads((HERE/"screen.json").read_text())["selected"]
    if kind is None:
        raise RuntimeError("No mechanism passed the locked development screen")
    base=HERE/"runs"/f"r{rep}"
    base.mkdir(parents=True,exist_ok=True)
    for split in ("train","val"):
        pair=[training(kind,rep,family,split) for family in FAMILIES]
        for k in ("lower","probe","xs","world"): np.testing.assert_array_equal(pair[0][k],pair[1][k])
        np.testing.assert_array_equal(np.sort(pair[0]["ys"]),np.sort(pair[1]["ys"]))
        for family,record in zip(FAMILIES,pair):
            packed(base/f"{family}_{split}.npz",**record)
    panel=test_panel(kind,rep)
    for k in ("trace","probe","standard_cmd","init","rest","goal","x","angles","amps"):
        np.testing.assert_array_equal(panel[k][::2],panel[k][1::2])
    assert not np.intersect1d(panel["x"],pair[0]["xs"]).size
    packed(base/"test.npz",**panel)
    print("Data verified",rep,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("screen","data"))
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if args.stage=="screen":
        screen()
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(generate,REPS))