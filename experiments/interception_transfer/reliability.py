"""Balanced load coverage for the follow-up to the planar interception study."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

for thread_option in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_option] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs" / "reliability"
SOURCE = Path(os.environ.get("PLANAR_SOURCE", str(HERE.parent / "action_map_transfer")))
sys.path.insert(0, str(SOURCE))
import study_data as sd
import learner
import numpy as np
import torch

HISTORIES = ("direct", "reverse", "independent")
LEVELS = 16
SEED_NAMESPACES = {"train": 83117001, "val": 83117002}


def assignments(seed, split):
    """Keep horizontal loads and episode positions paired across histories."""
    rng = np.random.default_rng([SEED_NAMESPACES[split], seed, 0])
    positive = (np.arange(8) + rng.uniform(.05, .95, 8)) / 8
    loads = np.sort(np.concatenate((-positive, positive)))
    np.testing.assert_array_equal(loads, -loads[::-1])
    repeats = 64 if split == "train" else 4
    horiz = rng.permutation(np.repeat(np.arange(LEVELS), repeats))
    vertical = {history: np.empty_like(horiz) for history in HISTORIES}
    # Validation is a shared balanced set for logging at fixed checkpoints.
    offsets = rng.permutation(LEVELS)[:4]
    indices = np.arange(LEVELS)
    for row in indices:
        positions = rng.permutation(np.flatnonzero(horiz == row))
        if split == "train":
            independent = np.repeat(indices, 4)
            for history, emphasis in (("direct", row), ("reverse", LEVELS-1-row)):
                vertical[history][positions] = np.concatenate((indices, np.full(48, emphasis)))
            vertical["independent"][positions] = independent
        else:
            for history in HISTORIES:
                vertical[history][positions] = (offsets + row) % LEVELS
    for history, vert in vertical.items():
        counts = np.bincount(LEVELS*horiz + vert, minlength=LEVELS**2).reshape(LEVELS, LEVELS)
        np.testing.assert_array_equal(counts.sum(0), np.full(LEVELS, repeats))
        np.testing.assert_array_equal(counts.sum(1), np.full(LEVELS, repeats))
        if split == "train":
            expected = np.ones((LEVELS, LEVELS), int)
            if history == "independent":
                expected *= 4
            else:
                expected[indices, indices if history == "direct" else indices[::-1]] += 48
            np.testing.assert_array_equal(expected, counts)
            r = {"direct": .75, "reverse": -.75, "independent": 0}[history]
            np.testing.assert_allclose(np.corrcoef(loads[horiz], loads[vert])[0,1], r, atol=1e-12)
    return loads, horiz, vertical


def generate_history(seed, split, loads, horiz, vert):
    """Replay the original planar training movements with crossed load assignments."""
    rng = np.random.default_rng([SEED_NAMESPACES[split], seed, 1])
    records = {key: [] for key in learner.SEQUENCES}
    for start in range(0, len(horiz), 16):
        sl = slice(start,start+16)
        init, rest, goal = map(np.stack, zip(*(sd.starts(rng, bool(i % 2)) for i in range(start, start+16))))
        real = [sd.world("inertia", x, y, s) for x,y,s in zip(loads[horiz[sl]], loads[vert[sl]], init)]
        diagnostic = [sd.world("inertia", x, 0., s) for x,s in zip(loads[horiz[sl]], init)]
        probe = sd.right(init[:,1:4])
        support = sd.recording(diagnostic, init, probe)
        state = rest.copy()
        for _ in range(int(rng.choice([0,0,1,2,4,6,8]))):
            angles = rng.uniform(-.85, .85, (16,1))
            amplitudes = rng.uniform(.1, .85, (16,1))
            motor = sd.options(state, goal, angles, amplitudes)[:,0]
            state = sd.moves(real, state, motor)[:,-1]
        angles = rng.uniform(-np.deg2rad(65), np.deg2rad(65), (16,1))
        amplitudes = rng.random((16,1))
        amplitudes[rng.random(16) < 1/sd.N] = 0
        motor = sd.options(state, goal, angles, amplitudes)[:,0]
        records["lower"].append(support)
        records["upper"].append(sd.recording(real, state, motor))
        records["probe"].append(np.repeat(probe[:,None],8,axis=1))
        records["query"].append(np.repeat(motor[:,None],8,axis=1))
    return dict(**{k:np.concatenate(v) for k,v in records.items()}, xs=loads, xid=horiz, yid=vert)


def prepare(seed):
    out = ROOT / "runs" / f"r{seed}"
    out.mkdir(exist_ok=True, parents=True)
    markers = out / "inputs.json"
    src_hashes = {p.name:sd.sha(p) for p in (Path(__file__), Path(sd.__file__), Path(learner.__file__))}
    if markers.exists():
        earlier = json.loads(markers.read_text())
        assert earlier["sources"] == src_hashes
        assert all(sd.sha(out/n) == check for n,check in earlier["datasets"].items())
        return
    hashes = {}
    held_out_levels = {}
    for split in SEED_NAMESPACES:
        loads, horiz, vertical = assignments(seed, split)
        held_out_levels[split] = loads
        first = None
        for history in HISTORIES:
            d = first if split == "val" and first is not None else generate_history(seed, split, loads, horiz, vertical[history])
            if first is None:
                first = d
            for key in ("lower","probe","xs","xid"):
                np.testing.assert_array_equal(d[key], first[key])
            np.testing.assert_array_equal(d["yid"], vertical[history])
            dest = out / f"{history}_{split}.npz"
            sd.packed(dest, **d)
            hashes[dest.name] = sd.sha(dest)
    assert not np.intersect1d(*held_out_levels.values()).size
    temp = markers.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(sources=src_hashes, datasets=hashes), indent=2), encoding="utf8")
    temp.replace(markers)


def fit(job):
    seed, hist, arch, method = job
    learner.train_fit(ROOT, seed, hist, arch, method)
    print("Fit", *job, flush=True)


def audit(seed):
    logs = []
    calibrations = []
    for hist,arch,method in itertools.product(HISTORIES, learner.ARCHES, learner.METHODS):
        folder = learner.fit_folder(ROOT, seed, hist, arch, method)
        with (folder / "history.csv").open() as f:
            logs.append([row["episodes"] for row in csv.DictReader(f)])
        ck = torch.load(folder/"step2400.pt", weights_only=True)
        assert ck["update"] == 2400 and ck["signature"][3:] == [
            sd.sha(folder.parent / f"{hist}_{split}.npz") for split in ("train","val")]
        if arch == "map":
            calibrations.append(ck["calibration"])
    assert all(log == logs[0] for log in logs)
    assert all(c == calibrations[0] for c in calibrations)
    print("Verified",seed,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "fit", "audit"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "data":
        ROOT.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SOURCE / "screen.json", ROOT / "screen.json")
        fn, jobs = prepare, sd.REPS
    elif args.stage == "fit":
        fn, jobs = fit, itertools.product(sd.REPS, HISTORIES, learner.ARCHES, learner.METHODS)
    else:
        fn, jobs = audit, sd.REPS
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fn, jobs))


if __name__ == "__main__":
    main()
