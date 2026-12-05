"""Build paired training curricula and independent held-out validation panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import decision_panels as grouped
import panels
from command_transition import FAMILIES
from sequence_reach import worlds, physics, rollout_sequence
from whole_sequence import retained_path

SEEDS = {"development": tuple(range(285101,285106)), "qualification": tuple(range(297101,297107)),
         "final": tuple(range(298101,298113))}
STREAMS = {"development": 28511001, "qualification": 29721001, "final": 29821001}
PANEL_STREAM = {"qualification": 29722001, "final": 29822001}
DATA = HERE / "data"


def original_path(phase, seed):
    if phase == "development":
        return PARENT / "decision_runs" / "development" / f"r{seed}"
    return DATA / phase / f"r{seed}"


def source_path(phase, seed, curriculum):
    if curriculum == "narrow" and phase == "development":
        return original_path(phase, seed) / "source.npz"
    return DATA / phase / f"r{seed}" / f"source_{curriculum}.npz"


def load_source(phase, seed, curriculum):
    return panels._read(source_path(phase, seed, curriculum))


def expand_training(narrow, curriculum, seed):
    """Keep all random source load and command-library draws, changing only initial poses."""
    rng = np.random.default_rng([29723001, seed])
    n = len(narrow["rest"])
    if curriculum == "broad":
        centers = physics.POSTURES[np.arange(n) % 2]
        q = centers + rng.uniform(-.20,.20,(n,4))
    elif curriculum == "bridge":
        blend = rng.uniform(0,1,(n,1))
        q = (1-blend)*physics.POSTURES[0]+blend*physics.POSTURES[1]+rng.uniform(-.15,.15,(n,4))
    else:
        raise ValueError(curriculum)
    initial = physics.initial_state(q)
    target = physics.hand(initial) + .02*worlds.Z
    rest = initial.copy()
    for _ in range(5):
        jac = physics.jacobian(rest)
        rest[:,:4] += (np.linalg.pinv(jac) @ (target-physics.hand(rest))[...,None])[...,0]
    np.testing.assert_allclose(physics.hand(rest), target, atol=1e-8, rtol=0)
    goal = target+.10*worlds.Z
    probe = worlds.motor(initial,worlds.X)
    trace = worlds.record(initial,probe,narrow["x"],np.zeros(n))
    bank = np.empty_like(narrow["group_commands"])
    for block in range(n//32):
        rows=slice(block*32,(block+1)*32)
        for j in range(4):
            bank[rows,j]=retained_path(rest[rows],goal[rows],narrow["group_grid"][rows,j],
                narrow["group_slot"][rows,j],narrow["group_draws"][block,j])
    out = {k:narrow[k] for k in ("x","xid","levels","grid","slot","draws","group_grid",
                                  "group_slot","group_draws","source_namespace","repeat")}
    out.update(rest=rest,initial=initial,goal=goal,commands=bank[:,0],group_commands=bank,
               trace=trace,probe=np.repeat(probe[:,None],8,axis=1),curriculum=np.array(curriculum))
    for h in FAMILIES:
        y=narrow[h+"_ys"]
        full=rollout_sequence(rest[:,None],bank,narrow["x"][:,None],y[:,None],full=True)
        out[h+"_landings"]=physics.hand(full[:,:,-1])
        out[h+"_states"]=np.concatenate((rest[:,None],full[:,0]),axis=1)
        out[h+"_ys"]=y
        np.testing.assert_array_equal(out[h+"_ys"],narrow[h+"_ys"])
        np.testing.assert_allclose(physics.hand(out[h+"_states"][:,-1]),out[h+"_landings"][:,0],atol=1e-12)
    return out


def make_source(phase, seed, curriculum):
    target=source_path(phase,seed,curriculum)
    if target.exists():
        return
    if curriculum=="narrow":
        key="extended_"+phase
        grouped.NAMESPACES[key]=(STREAMS[phase],PANEL_STREAM[phase])
        grouped.REPEATS[key]=SEEDS[phase]
        data=grouped._make_source(key,seed)
    else:
        data=expand_training(load_source(phase,seed,"narrow"),curriculum,seed)
    panels._save(target,data)


def make_panel(phase, seed):
    folder=original_path(phase,seed)
    if phase=="development":
        return
    for idx in range(4):
        pp=folder/f"panel_{idx}.npz"
        pr=folder/f"practice_{idx}.npz"
        if not pp.exists():
            key=f"extended_{phase}_{idx}"
            panels.PANEL_SEEDS[key]=PANEL_STREAM[phase]+idx
            panel=panels.create_panel(key,seed)
            panels._save(pp,panel)
        panel=panels._read(pp)
        if not pr.exists():
            panels._save(pr,panels._make_practice(panel,seed*10+idx))


def panelset(phase,seed):
    folder=original_path(phase,seed)
    if phase=="development":
        return [(panels._read(folder/"panel.npz"),panels._read(folder/"practice.npz"))]
    return [(panels._read(folder/f"panel_{i}.npz"),panels._read(folder/f"practice_{i}.npz")) for i in range(4)]


def job(params):
    phase,seed,curricula,do_panel=params
    if phase=="final" and not (HERE/"FINAL_FREEZE.md").exists():
        raise RuntimeError("Final evaluation not released")
    for curriculum in curricula:
        make_source(phase,seed,curriculum)
        print(f"{seed} source {curriculum} ready",flush=True)
    if do_panel:
        make_panel(phase,seed)
        print(f"{seed} paired panels ready",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=SEEDS)
    p.add_argument("--curricula",nargs="+",choices=["narrow","broad","bridge"],default=["narrow"])
    p.add_argument("--panels",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    jobs=[(a.phase,seed,a.curricula,a.panels) for seed in SEEDS[a.phase]]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(job,jobs))

