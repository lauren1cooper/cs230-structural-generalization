"""Generate separate development, training, validation, and test worlds."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reach3d_structure"))
import physics

SEEDS = (101, 202, 303, 404, 505)
HISTORIES = ("positive", "negative", "mixed")
MODELS = tuple(product(("graph", "map"), ("supervised", "grbal")))
SPLIT = dict(development=121401, train=121402, val=121403, test=121404)
X = np.array([1., 0., 0.])
Z = np.array([0., 0., 1.])
STEPS = 8
DECISIONS = 12


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def bases(rng, n, held_out):
    centers = np.arange(n) % 2 + (2 if held_out else 0)
    q = physics.POSTURES[centers] + rng.uniform(-.045,.045,(n,4))
    initial = physics.initial_state(q)
    target = physics.hand(initial) + .02*Z
    rest = initial.copy()
    for _ in range(5):
        J = physics.jacobian(rest)
        rest[:,:4] += (np.linalg.pinv(J) @ (target-physics.hand(rest))[...,None])[...,0]
    np.testing.assert_allclose(physics.hand(rest), target, atol=1e-8)
    return initial, rest, target+.10*Z


def motor(state, direction):
    return .70*physics.nominal_command(state, physics.hand(state)+.10*direction)


def record(state, cmd, h, v):
    observations = physics.rollout(state,cmd,"inertia",h,v,physics.hand(state))
    return np.concatenate((state[:,None],observations),axis=1)


def panel(seed, development=False):
    rng = np.random.default_rng([SPLIT["development" if development else "test"],seed])
    blocks = 6 if development else 4
    i,r,g = bases(rng,blocks,not development)
    block, strength_id, rule = np.indices((blocks,4,2)).reshape(3,-1)
    low = rng.uniform(.20,.42,blocks)
    high = rng.uniform(.62,.88,blocks)
    levels = np.stack((-high,-low,low,high),axis=1)
    x = levels[block,strength_id]
    y = np.where(rule==0,x,-x)
    init, rest, goal = i[block],r[block],g[block]
    probe,standard = motor(init,X),motor(rest,Z)
    trace = record(init,probe,x,np.zeros_like(x))
    truth = physics.hand(record(rest,standard,x,y)[:,-1])
    neutral = physics.hand(record(rest,standard,x,np.zeros_like(x))[:,-1])
    pool_seeds = rng.integers(2**30,size=DECISIONS)
    pool = physics.candidates(rest,goal,int(pool_seeds[0]))
    candidate_truth = physics.hand(physics.rollout(rest[:,None],pool,"inertia",x[:,None],y[:,None],physics.hand(rest)[:,None])[:,:,-1])
    for values in (init,rest,goal,trace,probe,standard,pool):
        np.testing.assert_array_equal(values[::2],values[1::2])
    return dict(init=init,rest=rest,goal=goal,trace=trace,probe=np.repeat(probe[:,None],STEPS,axis=1),
                standard_cmd=standard,standard_truth=truth,standard_neutral=neutral,
                candidate_truth=candidate_truth,x=x,y=y,rule=rule,block=block,strength_id=strength_id,pool_seeds=pool_seeds)


def screen():
    p = panel(0,True)
    obs = (physics.hand(p["trace"][:,-1])-physics.hand(p["init"]))[:,0].reshape(-1,4,2)
    cue = float(np.abs(obs[:,0,0]-obs[:,-1,0]).mean()*1000)
    vertical = p["standard_truth"][:,2].reshape(-1,4,2)
    diff = 1000*(vertical[:,:,0]-vertical[:,:,1])
    gap=float(np.abs(diff).mean())
    low,high=float(diff[:,:2].mean()),float(diff[:,2:].mean())
    result=dict(cue_span_mm=cue,vertical_gap_mm=gap,low_mm=low,high_mm=high,
                identical_diagnostic=True,qualified=bool(cue>=1 and gap>=.5 and low>0 and high<0))
    (HERE/"screen.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    if not result["qualified"]:
        raise ValueError(result)
    print(result,flush=True)


def generate(seed):
    if not json.loads((HERE/"screen.json").read_text())["qualified"]:
        raise RuntimeError("Development gate failed")
    folder = HERE/"runs"/f"r{seed}"
    for split,n in (("train",1024),("val",64)):
        rng=np.random.default_rng([SPLIT[split],seed])
        m=int(np.sqrt(n))
        pos=(np.arange(m//2)+rng.uniform(.1,.9,m//2))/(m//2)
        levels=np.r_[-pos[::-1],pos]
        hidx,vidx=np.indices((m,m)).reshape(2,-1)[:,rng.permutation(n)]
        x=levels[hidx]
        init,rest,goal=bases(rng,n,False)
        probe=motor(init,X)
        lower=record(init,probe,x,np.zeros(n))
        seeds=rng.integers(2**30,size=9)
        warm=rng.choice([0,0,1,2,4,6,8],size=n)
        choices=rng.integers(0,32,(9,n))
        choices[8,rng.random(n)<.25]=1
        for history in HISTORIES:
            y={"positive":x,"negative":-x,"mixed":levels[vidx]}[history]
            np.testing.assert_array_equal(np.sort(y),np.sort(x))
            if history=="mixed":
                assert abs(np.corrcoef(x,y)[0,1])<1e-10
            s=rest.copy()
            for k in range(8):
                selected=np.flatnonzero(warm>k)
                u=physics.candidates(s[selected],goal[selected],int(seeds[k]))[np.arange(len(selected)),choices[k,selected]]
                s[selected]=record(s[selected],u,x[selected],y[selected])[:,-1]
            u=physics.candidates(s,goal,int(seeds[8]))[np.arange(n),choices[8]]
            save(folder/f"{history}_{split}.npz",lower=lower,probe=np.repeat(probe[:,None],8,axis=1),
                 upper=record(s,u,x,y),query=np.repeat(u[:,None],8,axis=1),xs=x,ys=y)
    save(folder/"test.npz",**panel(seed))
    print("Saved splits",seed,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="screen": screen()
    elif sys.argv[1]=="data":
        for s in SEEDS: generate(s)

