"""Train the original 3D dynamics models on the exact balanced 2D load assignments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
import os
from pathlib import Path
import shutil
import sys

for thread_option in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_option] = "1"

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "reach3d_transfer"
PLANAR = HERE.parent / "interception_transfer" / "runs" / "reliability" / "runs"
sys.path.insert(0, str(SOURCE))
import worlds
import training
import numpy as np
import torch

training.HERE = HERE
MATCH = dict(positive="direct", negative="reverse", mixed="independent")
SPLITS = dict(train=27123101, val=27123102)


def source_assignments(seed, split):
    folder = PLANAR / f"r{seed}"
    manifest = json.loads((folder / "inputs.json").read_text())
    vertical = {}
    source_hashes = {}
    for history, old in MATCH.items():
        path = folder / f"{old}_{split}.npz"
        source_hashes[history] = training.sha(path)
        assert source_hashes[history] == manifest["datasets"][path.name]
        with np.load(path) as saved:
            if history == "positive":
                levels, horizontal = saved["xs"], saved["xid"]
            np.testing.assert_array_equal(saved["xs"], levels)
            np.testing.assert_array_equal(saved["xid"], horizontal)
            vertical[history] = saved["yid"]
    assert len(levels) == 16 and len(horizontal) == (1024 if split=="train" else 64)
    np.testing.assert_array_equal(levels, -levels[::-1])
    for history, idx in vertical.items():
        counts = np.bincount(horizontal*16+idx, minlength=256).reshape(16,16)
        np.testing.assert_array_equal(counts.sum(0), counts.sum(1))
        assert (counts.sum(0) == len(horizontal)//16).all()
        if split == "train":
            expected = np.full((16,16), 4 if history == "mixed" else 1, int)
            diag = np.arange(16)
            if history != "mixed":
                expected[diag,diag if history == "positive" else diag[::-1]] += 48
            np.testing.assert_array_equal(counts, expected)
            np.testing.assert_allclose(np.corrcoef(levels[horizontal],levels[idx])[0,1],
                dict(positive=.75, negative=-.75, mixed=0)[history], atol=1e-12)
        else:
            np.testing.assert_array_equal(idx,vertical["positive"])
    return levels, horizontal, vertical, source_hashes


def generate_split(seed, split, folder):
    levels, horiz, vert, planar_hashes = source_assignments(seed, split)
    rng = np.random.default_rng([SPLITS[split], seed])
    x = levels[horiz]
    n = len(x)
    init, rest, goal = worlds.bases(rng, n, False)
    probe = worlds.motor(init, worlds.X)
    support = worlds.record(init, probe, x, np.zeros(n))
    probes = np.repeat(probe[:,None], 8, axis=1)
    # Draw exactly the same commands/indices and number of preliminary actions as worlds.generate.
    seeds = rng.integers(2**30, size=9)
    warm = rng.choice([0,0,1,2,4,6,8], size=n)
    choices = rng.integers(0,32,(9,n))
    choices[8,rng.random(n)<.25] = 1
    hashes = {}
    for history in MATCH:
        y = levels[vert[history]]
        state = rest.copy()
        for k in range(8):
            idx = np.flatnonzero(warm>k)
            options = worlds.physics.candidates(state[idx], goal[idx], int(seeds[k]))
            motor = options[np.arange(len(idx)),choices[k,idx]]
            state[idx] = worlds.record(state[idx],motor,x[idx],y[idx])[:,-1]
        options = worlds.physics.candidates(state,goal,int(seeds[8]))
        command = options[np.arange(n),choices[8]]
        data = dict(lower=support, probe=probes, upper=worlds.record(state,command,x,y),
                    query=np.repeat(command[:,None],8,axis=1), xs=x, ys=y,
                    levels=levels, xid=horiz, yid=vert[history])
        for key in ("lower","upper","probe","query"):
            assert np.isfinite(data[key]).all()
        path = folder / f"{history}_{split}.npz"
        worlds.save(path,**data)
        hashes[path.name] = training.sha(path)
    with np.load(folder / f"positive_{split}.npz") as reference:
        for history in ("negative","mixed"):
            with np.load(folder / f"{history}_{split}.npz") as other:
                for key in (reference.files if split=="val" else ("lower","probe","levels","xs","xid")):
                    np.testing.assert_array_equal(other[key],reference[key])
    return levels,hashes,planar_hashes


def prepare(seed):
    folder = HERE / "runs" / f"r{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    provenance = folder / "training_inputs.json"
    source_hashes = {p.name:training.sha(p) for p in map(Path, (
        __file__,worlds.__file__,worlds.physics.__file__,training.__file__,sys.modules[training.Dynamics.__module__].__file__))}
    if provenance.exists():
        m = json.loads(provenance.read_text())
        assert m["sources"] == source_hashes
        for split in SPLITS:
            assert source_assignments(seed,split)[3] == m["planar_files"][split]
        assert all(training.sha(folder/k)==v for k,v in m["datasets"].items())
        return
    hashes = {}
    planar = {}
    levels = {}
    for split in SPLITS:
        levels[split], files, planar[split] = generate_split(seed,split,folder)
        hashes.update(files)
    assert not np.intersect1d(levels["train"],levels["val"]).size
    temp = provenance.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(sources=source_hashes,planar_files=planar,datasets=hashes),indent=2))
    temp.replace(provenance)
    print("Prepared",seed,flush=True)


def audit(seed):
    folder = HERE / "runs" / f"r{seed}"
    expected_logs, calibration = None,None
    inputs = json.loads((folder / "training_inputs.json").read_text())["datasets"]
    signatures = {}
    rng = np.random.default_rng(800000+seed)
    expected_logs = [" ".join(map(str,rng.integers(1024,size=8))) for _ in range(2400)]
    for history,(arch,method) in itertools.product(MATCH,worlds.MODELS):
        fit = training.folder_for(seed,history,arch,method)
        with (fit/"history.csv").open() as stream:
            rows = list(csv.DictReader(stream))
            assert [r["episodes"] for r in rows] == expected_logs
            np.testing.assert_array_equal([int(r["update"]) for r in rows],np.arange(1,2401))
            assert all(np.isfinite(float(r["objective_nmse"])) for r in rows)
        with (fit/"validation.csv").open() as stream:
            assert [int(r["update"]) for r in csv.DictReader(stream)] == list(range(0,2401,400))
        path = fit/"step2400.pt"
        ck = torch.load(path,weights_only=True,map_location="cpu")
        assert (ck["repeat"],ck["history"],ck["arch"],ck["method"],ck["update"]) == (seed,history,arch,method,2400)
        assert ck["signature"] == [training.sha(training.__file__),inputs[f"{history}_train.npz"],
            inputs[f"{history}_val.npz"],training.sha(HERE/"screen.json")]
        if arch=="map":
            if calibration is None:
                calibration=ck["calibration"]
            assert ck["calibration"]==calibration
        else:
            assert ck["calibration"] is None
        signatures[fit.name]=training.sha(path)
    temp=folder/"training_audit.tmp"
    temp.write_text(json.dumps(dict(final_checkpoints=signatures,steps_per_fit=2400,seed=seed),indent=2))
    temp.replace(folder/"training_audit.json")
    print("Verified",seed,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("data","fit","audit"))
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    if args.stage=="data":
        src=SOURCE/"screen.json"
        assert json.loads(src.read_text())["qualified"]
        shutil.copyfile(src,HERE/"screen.json")
        fn,jobs=prepare,worlds.SEEDS
    elif args.stage=="fit":
        fn=training.train
        jobs=[(s,h,a,m) for s,h,(a,m) in itertools.product(worlds.SEEDS,MATCH,worlds.MODELS)]
    else:
        fn,jobs=audit,worlds.SEEDS
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fn,jobs))


if __name__=="__main__":
    main()
