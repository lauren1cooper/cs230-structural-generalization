"""Source-world trajectories and matched offline fits for direct 3D reaches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import physics
from learner import (ActionMap, FIRST_RATE, JointGraph, MEMORY_RATE, Predictor, Scale,
                     WINDOW, private_weights, tensor)

HERE = Path(__file__).resolve().parent
TRAIN_UPDATES, BATCH, DECISIONS = 2400, 8, 125
REPEATS = (101, 202, 303, 404, 505)
HISTORIES = ("together", "opposite", "unrelated")
SPLITS = {"train": 73011, "validation": 73012}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_npz(path, **arrays):
    tmp = path.with_name("." + path.name + ".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def metadata(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def data_folder(root, seed):
    return root / "runs" / f"r{seed}"


def fit_folder(root, seed, history, arch, method):
    return data_folder(root, seed) / f"{history}_{arch}_{method}"


def source_data(root, seed, history, mechanism, split):
    folder = data_folder(root, seed)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{history}_{split}.npz"
    signature = metadata(dict(seed=seed, history=history, mechanism=mechanism, split=split,
                              physics=digest(physics.__file__), generator=digest(__file__)))
    if output.is_file():
        with np.load(output) as f:
            if f["signature"].item() != signature:
                raise ValueError(f"Source generation changed for {output}")
        return output
    rng = np.random.default_rng([SPLITS[split], seed])
    bins = 4 if split == "train" else 2
    magnitudes = (np.arange(bins) + rng.uniform(.2, .8, bins)) / bins
    levels = np.r_[-magnitudes[::-1], magnitudes]
    count = len(levels)
    # Exactly equal one-axis marginals across the three training histories.
    # The unrelated assignment is the Cartesian product, with zero correlation.
    grid = np.indices((count, count, 2, 4)).reshape(4, -1)
    horizontal, other, posture, corner = grid
    hx = levels[horizontal]
    vz = {"together": hx, "opposite": -hx, "unrelated": levels[other]}[history]
    if not np.array_equal(np.sort(hx), np.sort(vz)):
        raise AssertionError("Unbalanced axis marginals.")
    if history == "unrelated" and abs(np.corrcoef(hx, vz)[0, 1]) > 1e-12:
        raise AssertionError("The independent-world grid must have zero correlation.")
    # Each group starts from the same configurations with matched random draws.
    # These two posture centers are train/development centers; test centers 2,3
    # are reserved. Pose perturbations are fixed across histories for each seed.
    angles = physics.POSTURES[posture] + rng.uniform(-.045, .045, (len(hx), 4))
    state = physics.initial_state(angles)
    anchor = physics.hand(state)
    target = physics.goals(state)[np.arange(len(state)), corner]
    states = np.empty((len(state), DECISIONS * WINDOW + 1, 8), dtype=np.float32)
    actions = np.empty((len(state), DECISIONS, 4), dtype=np.float32)
    choices = np.empty((len(state), DECISIONS), dtype=np.uint8)
    pool_seeds = rng.integers(0, 2**31, DECISIONS)
    states[:, 0] = state
    for t, pool_seed in enumerate(pool_seeds):
        pool = physics.candidates(state, target, int(pool_seed))
        index = rng.integers(0, pool.shape[1], len(state))
        # Half of decisions follow the nominal goal-directed torque. The rest
        # cover the candidates the planner will compare, including zero.
        index[rng.random(len(state)) < .5] = 1
        u = pool[np.arange(len(state)), index]
        steps = physics.rollout(state, u, mechanism, hx, vz, anchor)
        states[:, 1+t*WINDOW:1+(t+1)*WINDOW] = steps
        actions[:, t] = u
        choices[:, t] = index
        state = steps[:, -1]
    write_npz(output, states=states, actions=actions, world_level=hx, vertical_level=vz,
              angles=angles, targets=target, corner=corner, posture=posture,
              pool_seeds=pool_seeds, choices=choices, signature=signature)
    return output


class Windows:
    """Support and query blocks are consecutive executed commands within a reach."""

    def __init__(self, states, actions, model):
        self.states = tensor(states)
        self.actions = tensor(actions)
        n, blocks, _ = self.actions.shape
        a = self.actions[:, :, None].expand(-1, -1, WINDOW, -1)
        prev = self.states[:, :-1].reshape(n, blocks, WINDOW, 8)
        nxt = self.states[:, 1:].reshape(n, blocks, WINDOW, 8)
        self.x = model.scale.inputs(prev, a)
        self.y = (nxt-prev-model.scale.values["delta_mean"]) / model.scale.values["delta_std"]
        self.memory = None
        if model.action_map is not None:
            with torch.no_grad():
                obs = model.action_map.observation(self.x, self.y)
                self.memory = torch.zeros(n, blocks, ActionMap.features)
                self.memory[:, 1] = obs[:, 0]
                for k in range(1, blocks-1):
                    self.memory[:, k+1] = self.memory[:, k].lerp(obs[:, k], MEMORY_RATE)

    def rows(self, episodes, blocks):
        a, b = blocks, blocks + 1
        before = None if self.memory is None else self.memory[episodes, a]
        after = None if self.memory is None else self.memory[episodes, b]
        return self.x[episodes, a], self.y[episodes, a], self.x[episodes, b], self.y[episodes, b], before, after


def losses(model, batch, meta):
    sx, sy, qx, qy, before, after = batch
    weights = private_weights(model.graph, len(sx))
    support = (model.predict(sx, weights, before)-sy).square().mean()
    prior = (model.predict(qx, weights, after)-qy).square().mean()
    adapted = model.after_observation(weights, sx, sy, before, FIRST_RATE, meta=meta)
    posterior = (model.predict(qx, adapted, after)-qy).square().mean()
    return support, prior, posterior


def validate(model, val, episodes, blocks):
    # Same validation windows across all four model/training cells. The common
    # fixed command tests an actual movement at the next state. CV extrapolates
    # observed joint speeds for 160 ms and never sees hidden physical parameters.
    squared_before, squared_after, rollout_err, cv_err = [], [], [], []
    for start in range(0, len(episodes), 32):
        e, k = episodes[start:start+32], blocks[start:start+32]
        batch = val.rows(e, k)
        sx, sy, qx, qy, mem_before, mem_after = batch
        weights = private_weights(model.graph, len(e))
        updated = model.after_observation(weights, sx, sy, mem_before, FIRST_RATE)
        with torch.no_grad():
            squared_before.extend((model.predict(qx, weights, mem_after)-qy).square().mean((1,2)).tolist())
            squared_after.extend((model.predict(qx, updated, mem_after)-qy).square().mean((1,2)).tolist())
            index = (k+1)*WINDOW
            initial = val.states[e, index]
            command = val.actions[e, k+1]
            s = initial
            for _ in range(WINDOW):
                s = s + model.scale.increment(model.predict(model.scale.inputs(s, command), updated, mem_after))
            actual = physics.hand(val.states[e, index+WINDOW].numpy())
            baseline = initial.numpy().copy()
            baseline[:, :4] += WINDOW * physics.DT * baseline[:, 4:]
            rollout_err.extend((1000*np.linalg.norm(physics.hand(s.numpy())-actual, axis=-1)).tolist())
            cv_err.extend((1000*np.linalg.norm(physics.hand(baseline)-actual, axis=-1)).tolist())
    return tuple(float(np.mean(a)) for a in (squared_before, squared_after, rollout_err, cv_err))


def load_rows(path):
    with np.load(path) as f:
        return f["states"], f["actions"]


def training_scale(states, actions):
    repeated = np.repeat(actions, WINDOW, axis=1)
    return Scale.fit(states, repeated)


def setup(train, arch):
    s, a = train
    scale = training_scale(s, a)
    graph = JointGraph()
    action_map = None
    if arch == "map":
        x = scale.inputs(tensor(s[:, :-1]), tensor(np.repeat(a, WINDOW, axis=1)))
        y = scale.targets(tensor(s))
        action_map = ActionMap(ActionMap.fit_reference(x, y))
    return Predictor(graph, scale, action_map)


def training(root, seed, history, arch, method):
    torch.set_num_threads(1)
    tr, va = (data_folder(root, seed) / f"{history}_{split}.npz" for split in SPLITS)
    output = fit_folder(root, seed, history, arch, method)
    output.mkdir(parents=True, exist_ok=True)
    final = output / f"step{TRAIN_UPDATES}.pt"
    src = Path(__file__).with_name("learner.py")
    core = Path(__file__).parents[1] / "spatial_shear" / "models.py"
    signature = metadata(dict(train=digest(tr), validation=digest(va), fit=digest(__file__),
                              learner=digest(src), shared=digest(core), seed=seed, method=method, arch=arch))
    if final.is_file():
        ck = torch.load(final, map_location="cpu", weights_only=True)
        if ck["signature"] != signature or not all((output/f).is_file() for f in ("history.csv","validation.csv","batches.npz")):
            raise ValueError(f"Checkpoint or logs disagree for {final}")
        return final
    torch.manual_seed(900000 + seed)
    rand = np.random.default_rng([900001, seed])
    source = load_rows(tr)
    model = setup(source, arch)
    train = Windows(*source, model)
    del source
    val = Windows(*load_rows(va), model)
    params = list(model.graph.parameters())
    if model.action_map is not None:
        params.extend(model.action_map.parameters())
    optimizer = torch.optim.Adam(params, lr=.001)
    n_train, n_val = len(train.states), len(val.states)
    episode = rand.integers(n_train, size=(TRAIN_UPDATES, BATCH))
    # Stratify time equally across the approach and the full 20-second reach.
    # First quarter of batches begin with a genuinely empty memory.
    full = rand.integers(DECISIONS-1, size=episode.shape)
    approach = rand.integers(12, size=episode.shape)
    mix = rand.random(episode.shape)
    block = np.where(mix < .25, 0, np.where(mix < .5, approach, full))
    val_episode = np.repeat(np.arange(n_val), 3)
    val_block = np.tile([0, 5, 80], n_val)
    batch_path = output / "batches.npz"
    write_npz(batch_path, episode=episode.astype(np.int16), block=block.astype(np.int16),
              validation_episode=val_episode, validation_block=val_block)
    start = time.perf_counter()
    with (output/"history.part.csv").open("w",newline="") as h, (output/"validation.part.csv").open("w",newline="") as v:
        history_log = csv.writer(h)
        validation_log = csv.writer(v)
        history_log.writerow(["update","objective_nmse","support_nmse","query_theta_nmse","query_prime_nmse"])
        validation_log.writerow(["update","query_theta_nmse","query_prime_nmse","forecast_mm","constant_velocity_mm"])
        validation_log.writerow([0, *validate(model, val, val_episode, val_block)])
        for t in range(TRAIN_UPDATES):
            support, prior, post = losses(model, train.rows(episode[t], block[t]), method=="grbal")
            loss = post if method=="grbal" else .5*(support+prior)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {output}, update {t+1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history_log.writerow([t+1,float(loss.detach()),float(support.detach()),float(prior.detach()),float(post.detach())])
            if (t+1)%400==0 or t+1==TRAIN_UPDATES:
                scores = validate(model, val, val_episode, val_block)
                if not np.isfinite(scores).all():
                    raise FloatingPointError(f"Nonfinite validation at {output}, update {t+1}")
                validation_log.writerow([t+1,*scores])
                h.flush()
                v.flush()
    for filename in ("history","validation"):
        os.replace(output/f"{filename}.part.csv", output/f"{filename}.csv")
    checkpoint = dict(arch=arch, method=method, history=history, seed=seed, update=TRAIN_UPDATES,
                      graph=model.graph.state_dict(), scale=model.scale.values,
                      map=None if model.action_map is None else model.action_map.state_dict(),
                      parameters=sum(p.numel() for p in params), seconds=time.perf_counter()-start,
                      signature=signature)
    tmp = output/"checkpoint.part"
    torch.save(checkpoint,tmp)
    os.replace(tmp,final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("--mechanism", required=True, choices=physics.LAWS)
    fit = sub.add_parser("train")
    fit.add_argument("--arch", required=True, choices=("gnn","map"))
    fit.add_argument("--method", required=True, choices=("ordinary","grbal"))
    for p in (data,fit):
        p.add_argument("--seed", type=int, choices=REPEATS, required=True)
        p.add_argument("--history", choices=HISTORIES, required=True)
    args = parser.parse_args()
    if args.command=="data":
        for split in SPLITS:
            print(source_data(HERE,args.seed,args.history,args.mechanism,split),flush=True)
    else:
        print(training(HERE,args.seed,args.history,args.arch,args.method),flush=True)


if __name__=="__main__":
    main()

