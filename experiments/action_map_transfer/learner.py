"""Fit paired graph dynamics with and without a learned diagnostic-to-command response."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "physical_rule_screen"))
from compare import REPS, sha, tip
from models import Dynamics, Scale, private_weights, tensor
import numpy as np
import torch
from torch import nn

ARCHES = ("graph", "map")
METHODS = ("supervised", "grbal")
FAMILIES = ("direct", "reverse")
FIRST_RATE = 0.01
LATER_RATE = 0.001
TRAIN_RATE = 0.001
UPDATES = 2400
BATCH = 8
SEQUENCES = ("lower", "probe", "upper", "query")


def fit_folder(root, rep, family, arch, method):
    return root / "runs" / f"r{rep}" / f"{family}_{arch}_{method}"


def diagnostic_features(states, actions):
    # Pose and applied joint control are known before the diagnostic displacement.
    q = states[:, 0, :3]
    return np.column_stack((np.ones(len(q)), np.sin(q), np.cos(q), actions[:, 0]))


def diagnostic_displacement(states, axis):
    return tip(states[:, -1, :3])[:, axis] - tip(states[:, 0, :3])[:, axis]


class ResponseMap(nn.Module):
    """One measured action effect, with a learned state/command-dependent readout."""

    def __init__(self, calibration):
        super().__init__()
        self.calibration = calibration
        self.readout = nn.Linear(9, 6)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    @staticmethod
    def calibrate(states, actions, axis):
        design = diagnostic_features(states, actions)
        observed = diagnostic_displacement(states, axis)
        coefficients = np.linalg.lstsq(design, observed, rcond=1e-8)[0]
        residual = observed - design @ coefficients
        return {"axis": int(axis), "coefficients": coefficients.tolist(), "sd": max(float(residual.std()), 1e-6)}

    def evidence(self, states, actions):
        baseline = diagnostic_features(states, actions) @ self.calibration["coefficients"]
        residual = diagnostic_displacement(states, self.calibration["axis"]) - baseline
        return tensor(residual / self.calibration["sd"])

    def forward(self, x, evidence):
        return self.readout(x) * evidence.reshape((-1,) + (1,) * (x.ndim - 1))


class Learner:
    def __init__(self, graph, scale, response):
        self.graph = graph
        self.scale = scale
        self.response = response

    def evidence(self, states, actions):
        return self.response.evidence(states, actions) if self.response is not None else None

    def predict(self, x, params, evidence=None):
        value = self.graph(x, params)
        if self.response is not None and evidence is not None:
            value = value + self.response(x, evidence)
        return value

    def update(self, params, x, y, rate, evidence=None, meta=False):
        loss = (self.predict(x, params, evidence) - y).square().mean(dim=(1, 2)).sum()
        gradients = torch.autograd.grad(loss, params, create_graph=meta)
        return tuple(p - rate*g for p, g in zip(params, gradients))

    def initial(self, n):
        return private_weights(self.graph, n)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    graph = Dynamics(3, "graph")
    graph.load_state_dict(ck["graph"])
    response = None
    if ck["arch"] == "map":
        response = ResponseMap(ck["calibration"])
        response.load_state_dict(ck["response"])
    return Learner(graph, Scale(ck["scale"]), response)


def read_sequences(path):
    with np.load(path, allow_pickle=False) as z:
        data = {key:z[key] for key in SEQUENCES}
    n = len(data["lower"])
    for s,a in (("lower","probe"),("upper","query")):
        assert data[s].shape == (n, 9, 6) and data[a].shape == (n, 8, 3)
        assert np.isfinite(data[s]).all() and np.isfinite(data[a]).all()
    return data


def prepare(model, data):
    values = []
    for sk,ak in (("lower","probe"),("upper","query")):
        states = tensor(data[sk])
        values.extend((model.scale.inputs(states[:, :-1], tensor(data[ak])), model.scale.targets(states)))
    return (*values, model.evidence(data["lower"], data["probe"]))


def batch_losses(model, prepared, rows, meta):
    xa,ya,xb,yb,evidence = prepared
    xa,ya,xb,yb = xa[rows],ya[rows],xb[rows],yb[rows]
    e = None if evidence is None else evidence[rows]
    theta = model.initial(len(xa))
    theta_prime = model.update(theta, xa, ya, FIRST_RATE, meta=meta)
    support = (model.predict(xa, theta) - ya).square().mean()
    before = (model.predict(xb, theta, e) - yb).square().mean()
    after = (model.predict(xb, theta_prime, e) - yb).square().mean()
    return support, before, after


def validate(model, prepared):
    _,_,xb,yb,_ = prepared
    _,before,after = batch_losses(model, prepared, slice(None), False)
    with torch.no_grad():
        no_evidence = (model.predict(xb,None) - yb).square().mean()
    return [float(x.detach()) for x in (before,after,no_evidence)]


def save_checkpoint(path, model, optimizer, rng, rep, family, arch, method, step, elapsed, signature):
    value = dict(graph=model.graph.state_dict(), scale=model.scale.values, arch=arch,
                 calibration=model.response.calibration if model.response is not None else None,
                 response=model.response.state_dict() if model.response is not None else None,
                 optimizer=optimizer.state_dict(), batch_rng=rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(), repeat=rep, family=family, method=method,
                 update=step, elapsed_s=elapsed, signature=signature)
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    os.replace(tmp,path)


def train_fit(root, rep, family, arch, method):
    folder = fit_folder(root, rep, family, arch, method)
    folder.mkdir(parents=True, exist_ok=True)
    tr = folder.parent / f"{family}_train.npz"
    va = folder.parent / f"{family}_val.npz"
    screen = json.loads((root/"screen.json").read_text())
    signature = [sha(root/"screen.json"), sha(Path(__file__)), sha(Path(sys.modules["models"].__file__)), sha(tr), sha(va)]
    final = folder / "step2400.pt"
    if final.exists():
        checkpoint = torch.load(final,map_location="cpu",weights_only=True)
        if checkpoint["signature"]!=signature or not all((folder/f).is_file() for f in ("history.csv","validation.csv")):
            raise ValueError(f"Checkpoint inputs or training logs changed: {folder}")
        return
    training, validation = read_sequences(tr), read_sequences(va)
    torch.set_num_threads(1)
    torch.manual_seed(700000+rep)
    rng = np.random.default_rng(800000+rep)
    graph = Dynamics(3, "graph")
    scale = Scale.fit(np.concatenate([training["lower"],training["upper"]]),
                      np.concatenate([training["probe"],training["query"]]))
    response = None
    if arch == "map":
        response = ResponseMap(ResponseMap.calibrate(training["lower"],training["probe"],screen["cue_axis"]))
    model = Learner(graph,scale,response)
    params = list(graph.parameters()) + ([] if response is None else list(response.parameters()))
    optimizer = torch.optim.Adam(params,lr=TRAIN_RATE)
    train = prepare(model,training)
    val = prepare(model,validation)
    started = time.perf_counter()
    with (folder/"history.tmp.csv").open("w",newline="") as h, (folder/"validation.tmp.csv").open("w",newline="") as v:
        history, valid = csv.writer(h), csv.writer(v)
        history.writerow(["update","objective_nmse","query_theta_nmse","query_prime_nmse","episodes"])
        valid.writerow(["update","query_theta_nmse","query_prime_nmse","query_no_evidence_nmse"])
        valid.writerow([0,*validate(model,val)])
        save_checkpoint(folder/"step0000.pt",model,optimizer,rng,rep,family,arch,method,0,0.,signature)
        for step in range(1, UPDATES+1):
            rows = rng.integers(len(training["lower"]),size=BATCH)
            support,before,after = batch_losses(model,train,rows,meta=(method=="grbal"))
            loss = after if method=="grbal" else 0.5*(support+before)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Training loss at {folder}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.writerow([step,float(loss.detach()),float(before.detach()),float(after.detach())," ".join(map(str,rows))])
            if step%400==0:
                scores=validate(model,val)
                if not np.isfinite(scores).all(): raise FloatingPointError(f"Validation failed at {step}")
                valid.writerow([step,*scores])
                h.flush()
                v.flush()
                if step<UPDATES:
                    save_checkpoint(folder/f"step{step:04}.pt",model,optimizer,rng,rep,family,arch,method,step,time.perf_counter()-started,signature)
    os.replace(folder/"history.tmp.csv",folder/"history.csv")
    os.replace(folder/"validation.tmp.csv",folder/"validation.csv")
    save_checkpoint(final,model,optimizer,rng,rep,family,arch,method,UPDATES,time.perf_counter()-started,signature)


def run_grid(function):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from itertools import product
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--rep",type=int,nargs="+",default=REPS)
    parser.add_argument("--family",nargs="+",choices=FAMILIES,default=FAMILIES)
    parser.add_argument("--arch",nargs="+",choices=ARCHES,default=ARCHES)
    parser.add_argument("--method",nargs="+",choices=METHODS,default=METHODS)
    args=parser.parse_args()
    jobs=list(product(args.rep,args.family,args.arch,args.method))
    if args.workers==1:
        for i,job in enumerate(jobs,1):
            function(args.root,*job)
            print(i,"/",len(jobs),*job,flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            pending={pool.submit(function,args.root,*job):job for job in jobs}
            for i,future in enumerate(as_completed(pending),1):
                future.result()
                print(i,"/",len(jobs),*pending[future],flush=True)


if __name__ == "__main__":
    run_grid(train_fit)
