"""Compare closed-loop planners for 20 seconds on the original action-map checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import os
from pathlib import Path
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "action_map_transfer"
sys.path.insert(0, str(SOURCE))
from evaluate_map import ATTEMPTS, PATH_ATTEMPTS, adapt, forecasts
from learner import ARCHES, FAMILIES, FIRST_RATE, LATER_RATE, METHODS, fit_folder, load_model
from compare import DECISIONS as OLD_DECISIONS, N, REPS, World, innovations, moves, observe, options, read, sha, tip
from models import tensor
import numpy as np
import torch

DECISIONS = 125
INTERVALS = 8
CASE_BATCH = 8
GOAL_MM = 10.
EXTENSION_SEED = 951124
PLANNERS = ("greedy", "occupancy")


def extended_draws(panel, rep):
    """Retain historical innovations and generate the common suffix independently per block."""
    n = len(panel["block"])
    angles = np.empty((n, DECISIONS, N))
    amps = np.empty_like(angles)
    angles[:, :OLD_DECISIONS] = panel["angles"]
    amps[:, :OLD_DECISIONS] = panel["amps"]
    for block in np.unique(panel["block"]):
        rows = panel["block"] == block
        rng = np.random.default_rng([EXTENSION_SEED, rep, int(block)])
        for start in range(OLD_DECISIONS, DECISIONS, OLD_DECISIONS):
            a, b = innovations(rng)
            stop = min(start + OLD_DECISIONS, DECISIONS)
            angles[rows, start:stop] = a[:stop-start]
            amps[rows, start:stop] = b[:stop-start]
    if np.any(amps[:, :, 0] != 0):
        raise ValueError("Expected a zero command in every pool")
    return angles, amps


def select(scores, distance_mm):
    """Stable lexicographic ranking with the lowest index resolving exact ties."""
    if not np.isfinite(distance_mm).all():
        raise FloatingPointError("Nonfinite candidate distance")
    best = scores.max(axis=-1, keepdims=True)
    return np.where(scores == best, distance_mm, np.inf).argmin(axis=-1)


@torch.no_grad()
def candidate_scores(model, params, cue, state, motors, goals, planner, remaining):
    """Score imagined motion. Neither true world dynamics nor observed outcomes enter."""
    if planner == "greedy":
        end = forecasts(model, params, cue, state, motors)
        hits = np.zeros(end.shape[:2], dtype=np.uint8)
    else:
        u = tensor(motors)
        coast = torch.zeros_like(u)
        s = tensor(state)[:, None, :].expand(-1, u.shape[1], -1)
        angles = []
        horizon = INTERVALS if remaining == 1 else 2 * INTERVALS
        for step in range(horizon):
            control = u if step < INTERVALS else coast
            x = model.scale.inputs(s, control)
            s = s + model.scale.increment(model.predict(x, params, cue))
            angles.append(s[..., :3].numpy())
        predicted = tip(np.stack(angles)).astype(np.float32)
        if not np.isfinite(predicted).all():
            raise FloatingPointError("Nonfinite occupancy forecast")
        end = predicted[INTERVALS-1]
        all_distances = np.linalg.norm(predicted-goals[None, :, None, :], axis=-1) * 1000.
        hits = np.sum(all_distances <= GOAL_MM, axis=0, dtype=np.uint8)
    end_distance = np.linalg.norm(end - goals[:, None, :], axis=-1) * 1000.
    return end, end_distance, hits


def allocate(n):
    step_case = (ATTEMPTS, n)
    decisions = (*step_case, DECISIONS)
    return dict(states=np.empty((*step_case, DECISIONS+1, 11), np.float64),
                commands=np.empty((*decisions, 3), np.float64),
                choices=np.empty(decisions, np.uint8),
                predicted_end_mm=np.empty((*decisions, N), np.float64),
                predicted_hits=np.empty((*decisions, N), np.uint8),
                first_pool=np.empty((*step_case, N, 2), np.float32),
                distance_mm=np.empty((*step_case, DECISIONS*INTERVALS), np.float32),
                inside_bits=np.empty(decisions, np.uint8),
                paths=np.empty((PATH_ATTEMPTS, n, DECISIONS*INTERVALS+1, 2), np.float64),
                standard_predictions=np.empty((2,n,2), np.float32),
                standard_off=np.empty((n,2),np.float32))


def evaluate_panel(model, panel, kind, rep, planner, progress):
    n = len(panel["rest"])
    arrays = allocate(n)
    extended_angles, extended_amps = extended_draws(panel, rep)
    completed = 0
    for start in range(0, n, CASE_BATCH):
        ix = slice(start, min(n, start + CASE_BATCH))
        cases = range(ix.start, ix.stop)
        local = np.arange(len(cases))
        worlds = [World(kind, panel["x"][i], panel["y"][i], panel["init"][i,4:6]) for i in cases]
        goals = panel["goal"][ix]
        theta = tuple(p.detach() for p in model.initial(len(cases)))
        evidence = model.evidence(panel["trace"][ix], panel["probe"][ix])
        for t in range(ATTEMPTS):
            if t == 1:
                theta = adapt(model, theta, panel["trace"][ix], panel["probe"][ix], FIRST_RATE)
            elif t > 1:
                theta = adapt(model, theta, support, support_motors, LATER_RATE, evidence=evidence)
            cue = evidence if t else None
            state = panel["rest"][ix].copy()
            arrays["states"][t,ix,0] = state
            if t < 2:
                fixed = panel["standard_cmd"][ix, None, :]
                arrays["standard_predictions"][t,ix] = forecasts(model,theta,cue,observe(state),fixed)[:,0]
                if t == 1:
                    arrays["standard_off"][ix] = forecasts(model,theta,None,observe(state),fixed)[:,0]
            if t < PATH_ATTEMPTS:
                arrays["paths"][t,ix,0] = tip(state[:,1:4])
            for k in range(DECISIONS):
                pool = options(state, goals, extended_angles[ix,k], extended_amps[ix,k])
                end, distance, hits = candidate_scores(model,theta,cue,observe(state),pool,goals,planner,DECISIONS-k)
                picked = select(hits, distance)
                command = pool[local, picked]
                if k == 0:
                    arrays["first_pool"][t,ix] = end
                arrays["choices"][t,ix,k] = picked
                arrays["predicted_end_mm"][t,ix,k] = distance
                arrays["predicted_hits"][t,ix,k] = hits
                arrays["commands"][t,ix,k] = command
                observed = moves(worlds, state, command)
                if k == 0:
                    support = observe(np.concatenate((state[:, None], observed), axis=1))
                    support_motors = np.repeat(command[:, None], INTERVALS, axis=1)
                state = observed[:, -1]
                arrays["states"][t,ix,k+1] = state
                hand = tip(observed[:,:,1:4])
                actual_mm = 1000.*np.linalg.norm(hand-goals[:,None], axis=-1)
                arrays["distance_mm"][t,ix,k*INTERVALS:(k+1)*INTERVALS] = actual_mm
                arrays["inside_bits"][t,ix,k] = np.packbits(actual_mm <= GOAL_MM, axis=-1)[:,0]
                if t < PATH_ATTEMPTS:
                    arrays["paths"][t,ix,1+k*INTERVALS:1+(k+1)*INTERVALS] = hand
            completed += 1
            progress(completed)
    return arrays


def validate(arrays, old_path, planner):
    for key, array in arrays.items():
        if not np.isfinite(array).all():
            raise FloatingPointError(f"Nonfinite output: {key}")
    for t in range(ATTEMPTS):
        np.testing.assert_array_equal(arrays["choices"][t],
                                      select(arrays["predicted_hits"][t], arrays["predicted_end_mm"][t]))
    np.testing.assert_allclose(np.diff(arrays["states"][...,0],axis=2), .16, rtol=0,atol=1e-10)
    np.testing.assert_allclose(arrays["paths"][:,:,::INTERVALS],tip(arrays["states"][:PATH_ATTEMPTS,:,:,1:4]),
                               rtol=0,atol=1e-12)
    if np.any(arrays["predicted_hits"][:,:,-1] > INTERVALS):
        raise ValueError("Forecast reward extended beyond the deadline")
    with np.load(old_path,allow_pickle=False) as old:
        for key in ("standard_predictions", "standard_off"):
            np.testing.assert_array_equal(arrays[key],old[key])
        if planner == "greedy":
            for name, count in (("choices",OLD_DECISIONS), ("commands",OLD_DECISIONS),
                                ("states",OLD_DECISIONS+1), ("paths",OLD_DECISIONS*INTERVALS+1)):
                np.testing.assert_array_equal(arrays[name][:,:,:count],old[name])
            np.testing.assert_array_equal(arrays["first_pool"],old["first_pool"])


def file_signature(folder, panel_path):
    # Modules below are the instances actually used by the historical model and simulator.
    dependencies = {"physics":"physics", "worlds":"worlds", "gnn":"models", "learner":"learner",
                    "panel_generator":"panel", "compare":"compare", "original_evaluation":"evaluate_map"}
    paths = {key:Path(sys.modules[name].__file__) for key,name in dependencies.items()}
    paths.update(checkpoint=folder/"step2400.pt", prior_result=folder/"results.npz", panel=panel_path,
                 screen=SOURCE/"screen.json", protocol=HERE/"PROTOCOL.md", evaluation=Path(__file__))
    return {**{key:sha(path) for key,path in paths.items()}, "extension_seed":EXTENSION_SEED}


def write_status(path, content):
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(content),encoding="utf8")
    os.replace(tmp, path)


def evaluate_fit(output, rep, family, arch, method, planner):
    torch.set_num_threads(1)
    folder = fit_folder(SOURCE, rep, family, arch, method)
    panel_path = folder.parent / "test.npz"
    signature = file_signature(folder, panel_path)
    signature.update(planner=planner,repeat=rep,family=family,arch=arch,method=method)
    dest = output / f"r{rep}" / folder.name
    dest.mkdir(parents=True,exist_ok=True)
    raw = dest / f"{planner}.npz"
    if raw.is_file():
        with np.load(raw,allow_pickle=False) as previous:
            if json.loads(str(previous["signature"].item())) != signature:
                raise ValueError(f"Existing result has different inputs: {raw}")
        return
    status_path = dest / f"{planner}.progress.json"
    panel = read(panel_path)
    total = ATTEMPTS*((len(panel["rest"])+CASE_BATCH-1)//CASE_BATCH)
    started = time.time()
    last_stamp = 0.
    def status(count, phase="evaluating", error=None):
        nonlocal last_stamp
        now = time.time()
        if now-last_stamp > 8 or count == total or phase != "evaluating":
            write_status(status_path,dict(completed=count,total=total,status=phase,updated=now,started=started,
                                          host_pid=os.getpid(),error=error))
            last_stamp = now
    status(0)
    tmp = dest / f"{planner}.{uuid.uuid4().hex}.partial"
    try:
        with np.load(folder/"results.npz",allow_pickle=False) as prior:
            for key, input_key in (("checkpoint","checkpoint"),("panel","panel"),("learning","learner"),
                                   ("evaluation","original_evaluation"),("screen","screen")):
                if prior[key].item() != signature[input_key]:
                    raise ValueError(f"Prior provenance check failed for {key}: {folder}")
        model = load_model(folder/"step2400.pt")
        kind = json.loads((SOURCE/"screen.json").read_text())["selected"]
        arrays = evaluate_panel(model,panel,kind,rep,planner,status)
        validate(arrays,folder/"results.npz",planner)
        status(total,"saving")
        with tmp.open("xb") as stream:
            np.savez_compressed(stream,**arrays,signature=json.dumps(signature,sort_keys=True))
        os.replace(tmp,raw)
        status(total,"complete")
    except Exception as exc:
        status(json.loads(status_path.read_text())["completed"],"failed",repr(exc))
        if tmp.exists():
            tmp.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--output",type=Path,default=HERE/"runs")
    parser.add_argument("--rep",nargs="+",type=int,choices=REPS,default=REPS)
    parser.add_argument("--family",nargs="+",choices=FAMILIES,default=FAMILIES)
    parser.add_argument("--arch",nargs="+",choices=ARCHES,default=ARCHES)
    parser.add_argument("--method",nargs="+",choices=METHODS,default=METHODS)
    parser.add_argument("--planner",nargs="+",choices=PLANNERS,default=PLANNERS)
    args = parser.parse_args()
    jobs = list(itertools.product(args.rep,args.family,args.arch,args.method,args.planner))
    if len(jobs) != len(set(jobs)):
        raise ValueError("Duplicate fit/planner in requested grid")
    if args.workers == 1:
        for idx, job in enumerate(jobs,1):
            evaluate_fit(args.output,*job)
            print(f"{idx}/{len(jobs)}",*job,flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            pending = {pool.submit(evaluate_fit,args.output,*job):job for job in jobs}
            for idx, future in enumerate(as_completed(pending),1):
                future.result()
                print(f"{idx}/{len(jobs)}",*pending[future],flush=True)


if __name__ == "__main__":
    main()
