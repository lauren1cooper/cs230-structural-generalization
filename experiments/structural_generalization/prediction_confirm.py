"""Locked fresh-data evaluation for the independent 3D prediction investigation."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import sys

from prediction_diagnosis import (HERE,RELIABILITY,RUNS,HISTORIES,SEEDS,make_panel,options,
                                 save_case,worlds,evaluation,training)
import numpy as np
import torch
from prediction_candidates import corrected,direct

FRESH=RUNS/"fresh"
REPEATS=(6101,6202,6303,6404,6505,6606,6707,6808)
DRAWS=range(4)
TEST=202612024
TRAIN_SPLITS={"train":202612022,"val":202612023}
LOCK=HERE/"prediction_lock.json"

def load_source(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def source_hashes():
    paths=[HERE/n for n in ("prediction_protocol.md","prediction_confirm.py","prediction_candidates.py",
                           "prediction_diagnosis.py","prediction_models.py")]
    paths.extend([RELIABILITY/"train.py",HERE.parent/"interception_transfer"/"reliability.py",
                  Path(training.__file__),Path(worlds.__file__),Path(worlds.physics.__file__),
                  Path(evaluation.__file__),Path(sys.modules[training.Dynamics.__module__].__file__)])
    return {str(p.relative_to(HERE.parent)):training.sha(p) for p in paths}

def assignment_function():
    # The planar module imports a different simulator's global "worlds" module.
    # Load only its unchanged, pure assignment function and its two constants.
    path=HERE.parent/"interception_transfer"/"reliability.py"
    tree=ast.parse(path.read_text())
    selected=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name=="assignments":
            selected.append(node)
        if isinstance(node,ast.Assign) and node.targets[0].id in ("LEVELS","SEED_NAMESPACES","HISTORIES"):
            selected.append(node)
    env={"np":np}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),"exec"),env)
    return env["assignments"]

def prepare(seed):
    trainer=load_source("balanced3d",RELIABILITY/"train.py")
    assigner=assignment_function()
    def assignments(rep,split):
        levels,horiz,vertical=assigner(rep,split)
        return levels,horiz,{name:vertical[old] for name,old in trainer.MATCH.items()},{}
    trainer.source_assignments=assignments
    trainer.SPLITS=TRAIN_SPLITS
    training.HERE=FRESH
    folder=FRESH/"runs"/f"r{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"inputs.json"
    if receipt.exists():
        source=json.loads(receipt.read_text())
        assert source["lock"]==training.sha(LOCK)
        for n,sha in source["data"].items():
            assert training.sha(folder/n)==sha
    else:
        hashes={}
        for split in TRAIN_SPLITS:
            levels,files,_=trainer.generate_split(seed,split,folder)
            hashes.update(files)
            for old in SEEDS:
                with np.load(RELIABILITY/"runs"/f"r{old}"/f"mixed_{split}.npz") as prev:
                    assert not np.intersect1d(levels,prev["xs"]).size
        receipt.write_text(json.dumps(dict(lock=training.sha(LOCK),data=hashes),indent=2))
    return folder

def evaluate_original(folder,history,method,p):
    ck=folder/f"{history}_map_{method}"/"step2400.pt"
    model=training.load_model(ck)
    n=len(p["rest"])
    w=tuple(v.detach() for v in training.private_weights(model.graph,n))
    wp=evaluation.adapt(model,w,None,p["trace"],p["probe"],.01)
    c=model.evidence(p["trace"],p["probe"])
    cmds=options(p)
    std=[];cand=[]
    for params,cue in ((w,None),(wp,c)):
        std.append(evaluation.forecast(model,params,cue,p["rest"],p["standard_cmd"][:,None])[:,0])
        cand.append(evaluation.forecast(model,params,cue,p["rest"],cmds))
    return dict(standard=np.stack(std),candidates=np.stack(cand),cue=c.numpy())

def verify_panel(seed,folder,p):
    for k in ("init","trace","probe","rest","goal","standard_cmd"):
        np.testing.assert_array_equal(p[k][::2],p[k][1::2])
    cmds=options(p)
    np.testing.assert_array_equal(cmds[::2],cmds[1::2])
    for split in ("train","val"):
        with np.load(folder/f"mixed_{split}.npz") as f:
            assert not np.intersect1d(p["x"],f["xs"]).size
            assert not np.intersect1d(p["y"],f["ys"]).size
    local=worlds.physics
    for i in (0,1,16,17):
        s=p["rest"][i]
        path=local.rollout(s,np.vstack([p["standard_cmd"][i],cmds[i]]),"inertia",p["x"][i],p["y"][i],local.hand(s))
        np.testing.assert_allclose(local.hand(path[:,-1]),np.vstack([p["standard_truth"][i],p["candidate_truth"][i]]),atol=1e-12,rtol=0)

def run(seed):
    assert json.loads(LOCK.read_text())==source_hashes()
    torch.set_num_threads(1)
    folder=prepare(seed)
    for history in HISTORIES:
        for method in ("supervised","grbal"):
            training.train((seed,history,"map",method))
    panels=[make_panel(TEST,seed,d) for d in DRAWS]
    for draw,p in enumerate(panels):
        out=folder/f"panel_{draw}.npz"
        verify_panel(seed,folder,p)
        rec={}
        for h in HISTORIES:
            with np.load(folder/f"{h}_train.npz") as ds:
                rec[f"{h}_endpoint"],model=direct(ds,p)
                rec.update(corrected(folder,h,ds,p))
                for m in ("supervised","grbal"):
                    rec[f"{h}_map_{m}"]=evaluate_original(folder,h,m,p)
                if draw==0:
                    worlds.save(folder/f"{h}_endpoint_coefficients.npz",matrix=model.coef,motion_sd=model.motion_sd,
                                angle_center=model.center,posture_sd=model.posture_sd,cue_center=model.cue.center,
                                cue_coef=model.cue.coef,cue_neutral=model.cue.neutral,cue_scale=model.cue.scale)
        for record in rec.values():
            for k in ("candidates","standard"):
                np.testing.assert_allclose(record[k][:,::2],record[k][:,1::2],rtol=0,atol=5e-7)
        save_case(out,p,rec)
    print("Finished fresh repeat",seed,flush=True)

def main():
    args=argparse.ArgumentParser()
    args.add_argument("stage",choices=("lock","run"))
    args.add_argument("--workers",type=int,default=6)
    ns=args.parse_args()
    if ns.stage=="lock":
        assert not (FRESH/"runs").exists()
        LOCK.write_text(json.dumps(source_hashes(),indent=2))
        return
    assert json.loads(LOCK.read_text())==source_hashes()
    FRESH.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(RELIABILITY/"screen.json",FRESH/"screen.json")
    with ProcessPoolExecutor(max_workers=ns.workers) as executor:
        list(executor.map(run,REPEATS))

if __name__=="__main__":main()

