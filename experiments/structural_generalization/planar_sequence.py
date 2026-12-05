"""Build a family-blind planar torque library and test a committed reach."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"physical_rule_screen"))
import worlds as arm

ROOT=HERE/"timed_runs"/"planar_sequence"
LOCK=HERE/"planar_sequence_lock.json"
NAMESPACE={"development":27125211,"confirmation":27125212,"evaluation":27125213}
BLOCKS={"development":6,"confirmation":12}
DESIGN_LEVELS=(-.8,-.3,.3,.8)
HORIZONS=(3,4,5,6)


def fingerprint():
    files=[Path(__file__),HERE/"planar_sequence_protocol.md",Path(arm.__file__),
           HERE.parent/"brake_ten_reach"/"panel.py",HERE.parent/"brake_transfer_screen"/"physics.py",
           HERE.parent/"brake_transfer_screen"/"screen.py"]
    return {p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def distance(state,goal):
    return 1000*np.linalg.norm(arm.tip(state[...,1:4])-goal,axis=-1)


def library(initial,rest,goal,angles,amps):
    """Save the two paths selected per hypothetical world at each horizon."""
    collected={h:[] for h in HORIZONS}
    for x in DESIGN_LEVELS:
        for y in DESIGN_LEVELS:
            simulator=arm.World("inertia",x,y,initial[4:6])
            states=rest[None]
            command_history=np.empty((1,0,3))
            for step in range(max(HORIZONS)):
                pool=arm.options(states,goal,angles[step],amps[step])
                expanded=simulator.move(np.repeat(states,arm.N,axis=0),pool.reshape(-1,3))[:,-1]
                best=np.argsort(distance(expanded,goal),kind="stable")[:2]
                parent,choice=np.divmod(best,arm.N)
                states=expanded[best]
                command_history=np.concatenate((command_history[parent],pool[parent,choice,None]),axis=1)
                if step+1 in collected:
                    collected[step+1].append(command_history.copy())
    return {h:np.concatenate(paths) for h,paths in collected.items()}


def execute(simulator,start,torques):
    state=start
    for cmd in torques.transpose(1,0,2):
        state=simulator.move(state,cmd)[:,-1]
    return state


def simulate_block(job):
    phase,block,horizons=job
    random=lambda stream: np.random.default_rng([NAMESPACE[phase],block,stream])
    initial,rest,goal=arm.starts(random(0),bool(block%2))
    levels=np.asarray(arm.levels(random(1)))
    angles,amps=arm.innovations(random(2))
    pools=library(initial,rest,goal,angles,amps)
    probe=arm.right(initial[None,1:4])
    possible=np.stack([arm.observe(arm.World("inertia",h,0.,initial[4:6]).move(initial,probe)[0]) for h in levels])
    actual_traces=np.stack([arm.observe(arm.World("inertia",h,0.,initial[4:6]).move(initial,probe)[0]) for h in levels])
    raw=dict(initial=initial,rest=rest,goal=goal,probe=probe,levels=levels,angles=angles,amps=amps,
             possible_traces=possible,observations=actual_traces)
    np.testing.assert_allclose(arm.tip(rest[1:4])+[0,.10],goal,rtol=0,atol=1e-12)
    for horizon in horizons:
        pool=pools[horizon]
        endpoints=np.stack([[execute(arm.World("inertia",h,v,initial[4:6]),rest,pool)
                             for v in levels] for h in levels])
        miss=distance(endpoints,goal)
        picks=np.empty((4,2,3),int)
        actual=np.empty_like(picks,dtype=float)
        for i,observation in enumerate(actual_traces):
            plausible=np.flatnonzero(np.all(np.abs(possible-observation)<=1e-10,axis=(1,2)))
            assert i in plausible
            independent=miss[plausible].mean((0,1))
            for rule in (0,1):
                vertical=plausible if rule==0 else 3-plausible
                true_v=i if rule==0 else 3-i
                informed=miss[plausible,vertical].mean(0)
                decisions=np.array([informed.argmin(),independent.argmin(),miss[i,true_v].argmin()])
                replay=execute(arm.World("inertia",levels[i],levels[true_v],initial[4:6]),rest,pool[decisions])
                np.testing.assert_allclose(replay,endpoints[i,true_v,decisions],rtol=0,atol=1e-11)
                picks[i,rule]=decisions
                actual[i,rule]=distance(replay,goal)
        raw.update({f"commands_{horizon}":pool,f"states_{horizon}":endpoints,
                    f"choices_{horizon}":picks,f"miss_{horizon}":actual})
    target=ROOT/phase/f"block_{block}.npz"
    with target.open("xb") as f:
        np.savez_compressed(f,**raw)


def aggregate(phase,horizons):
    allrows={}
    chosen=None
    for horizon in horizons:
        parts=[]
        for b in range(BLOCKS[phase]):
            with np.load(ROOT/phase/f"block_{b}.npz") as data:
                cost=distance(data[f"states_{horizon}"],data["goal"])
                expected=data[f"miss_{horizon}"]
                for i in range(4):
                    for family in (0,1):
                        j=i if family==0 else 3-i
                        np.testing.assert_allclose(expected[i,family],cost[i,j,data[f"choices_{horizon}"][i,family]],atol=1e-9)
                        np.testing.assert_allclose(expected[i,family,2],cost[i,j].min(),atol=1e-9)
                parts.append(expected)
        arr=np.stack(parts)
        by_family={}
        for label,idx in (("positive",[0]),("negative",[1]),("both",[0,1])):
            a=arr[:,:,idx,:].reshape(-1,3)
            by_family[label]={"count":len(a),"mean_mm":a.mean(0).tolist(),"hit_count":(a<=10).sum(0).tolist(),
                              "gain_mm":float((a[:,1]-a[:,0]).mean())}
        passed=(all(by_family[h]["hit_count"][0]*2>=by_family[h]["count"] and by_family[h]["gain_mm"]>0
                    for h in ("positive","negative")) and by_family["both"]["gain_mm"]>=5)
        allrows[horizon]={"passed":passed,"families":by_family}
        if chosen is None and passed: chosen=horizon
    return {"phase":phase,"horizons":allrows,"first_passing_horizon":chosen}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("lock","development","confirmation"))
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.phase=="lock":
        assert not LOCK.exists() and not ROOT.exists()
        LOCK.write_text(json.dumps(fingerprint(),indent=2))
        return
    assert fingerprint()==json.loads(LOCK.read_text())
    horizons=HORIZONS
    if args.phase=="confirmation":
        selected=json.loads((HERE/"planar_sequence_development.json").read_text())["first_passing_horizon"]
        if selected is None: raise RuntimeError("Development gate failed")
        horizons=(selected,)
    folder=ROOT/args.phase
    folder.mkdir(parents=True,exist_ok=False)
    jobs=[(args.phase,b,horizons) for b in range(BLOCKS[args.phase])]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(simulate_block,jobs))
    result=aggregate(args.phase,horizons)
    (HERE/f"planar_sequence_{args.phase}.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
