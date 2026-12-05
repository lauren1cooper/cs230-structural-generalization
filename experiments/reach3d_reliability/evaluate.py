"""Single-observation tests in paired, unseen 3D arm worlds."""
import argparse
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time

for option in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "1"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "reach3d_transfer"
sys.path.insert(0, str(SOURCE))
import worlds
import evaluation
import training

TEST_SEED = 27123103
PANEL_NAME = "prediction_panel.npz"
FIT_OUTPUT = "prediction_test.npz"
INITIAL_EVALUATOR_SHA = "f84d35d3958bd1aa53ed0c48a4729f4f13e0012b2ab09b045428e9c4864c491a"
# Endpoints are calculated from joint angles predicted in float32. Allow eight
# single-precision units of arm length ONLY in the cross-batch audit.
TWIN_ATOL_M = 8*np.finfo(np.float32).eps*sum(worlds.physics.LINKS)


def panel_path(seed):
    return HERE / "runs" / f"r{seed}" / PANEL_NAME


def pool(panel):
    return worlds.physics.candidates(panel["rest"], panel["goal"], int(panel["pool_seeds"][0]))


def ensure_panel(seed):
    worlds.SPLIT["test"] = TEST_SEED
    p = worlds.panel(seed)
    physics = worlds.physics
    cmds = pool(p)
    for key in ("block", "strength_id", "x", "init", "rest", "goal", "trace", "probe", "standard_cmd",
                "standard_neutral"):
        np.testing.assert_array_equal(p[key][::2], p[key][1::2])
    np.testing.assert_array_equal(p["rule"], np.tile([0,1],16))
    np.testing.assert_array_equal(p["y"], np.where(p["rule"]==0,p["x"],-p["x"]))
    np.testing.assert_array_equal(cmds[::2],cmds[1::2])
    assert np.all(cmds[:,0] == 0) and (np.linalg.norm(cmds[:,1:],axis=-1)>0).all()
    np.testing.assert_allclose(physics.hand(p["rest"])-physics.hand(p["init"]),np.tile([0,0,.02], (32,1)),atol=1e-8,rtol=0)

    # Verify the vectorized panel on separate per-case forward simulations.
    paths=[]
    for i in range(32):
        init,rest=p["init"][i],p["rest"][i]
        diag=physics.rollout(init,p["probe"][i,0],"inertia",p["x"][i],0.,physics.hand(init))
        np.testing.assert_allclose(diag,p["trace"][i,1:],rtol=0,atol=1e-11)
        all_cmds=np.concatenate([p["standard_cmd"][i:i+1],cmds[i]])
        states=physics.rollout(rest,all_cmds,"inertia",p["x"][i],p["y"][i],physics.hand(rest))
        np.testing.assert_allclose(physics.hand(states[0,-1]),p["standard_truth"][i],rtol=0,atol=1e-12)
        np.testing.assert_allclose(physics.hand(states[1:,-1]),p["candidate_truth"][i],rtol=0,atol=1e-12)
        paths.append(np.concatenate((rest[None],states[0])))
    p["diagnostic_joints"]=physics.joints(p["trace"])
    p["standard_joints"]=physics.joints(np.stack(paths))
    p["diagnostic_hand"]=p["diagnostic_joints"][:,:,-1]
    p["standard_hand"]=p["standard_joints"][:,:,-1]
    p["initial_link_positions"]=p["diagnostic_joints"][:,0]
    p["reset_link_positions"]=p["standard_joints"][:,0]
    np.testing.assert_allclose(p["standard_hand"][:,-1],p["standard_truth"],atol=1e-12,rtol=0)
    path=panel_path(seed)
    if path.is_file():
        with np.load(path,allow_pickle=False) as prev:
            assert set(prev.files)==set(p)
            for key in p: np.testing.assert_array_equal(prev[key],p[key])
    else:
        worlds.save(path,**p)
    return p


def provenance(checkpoint,panel_file):
    files={"checkpoint":checkpoint,"panel":panel_file,"evaluator":Path(__file__),
           "prediction_updates":Path(evaluation.__file__),"learner":Path(training.__file__),
           "worlds":Path(worlds.__file__),"physics":Path(worlds.physics.__file__),"protocol":HERE/"PROTOCOL.md"}
    return {k:training.sha(v) for k,v in files.items()}


def validate(data):
    std, cand=data["standard_prediction"],data["candidate_prediction"]
    assert std.shape==(2,32,3) and cand.shape==(2,32,32,3)
    for p in (std,cand):
        np.testing.assert_allclose(p[:,::2],p[:,1::2],rtol=0,atol=TWIN_ATOL_M)
        assert np.isfinite(p).all()
    def dist(p,y):
        return np.sqrt(np.square(p.astype(float)-y).sum(-1))*1000
    np.testing.assert_allclose(data["standard_error_mm"],dist(std,data["standard_truth"]),rtol=0,atol=1e-9)
    np.testing.assert_allclose(data["candidate_error_mm"],dist(cand,data["candidate_truth"])[:,:,1:].mean(-1),
                               rtol=0,atol=1e-9)
    if "cue_test" in data:
        np.testing.assert_array_equal(data["cue_test"][::2],data["cue_test"][1::2])
        assert data["cue_train"].shape==(1024,) and data["cue_test"].shape==(32,)
        assert np.isfinite(data["cue_train"]).all() and np.isfinite(data["cue_test"]).all()


def replay_twins(model,p,std,cand):
    """Replay identical twins in matching batch positions, separately by family."""
    copies=[]
    for first in (0,1):
        rows=slice(first,None,2)
        state=np.ascontiguousarray(p["rest"][rows])
        trace=np.ascontiguousarray(p["trace"][rows])
        motors=np.ascontiguousarray(p["probe"][rows])
        standard=np.ascontiguousarray(p["standard_cmd"][rows,None])
        candidates=np.ascontiguousarray(pool(p)[rows])
        w=tuple(v.detach() for v in training.private_weights(model.graph,len(state)))
        e=model.evidence(trace,motors)
        wp=evaluation.adapt(model,w,None,trace,motors,.01)
        check=[]
        for k,(weights,cue) in enumerate(((w,None),(wp,e))):
            single=evaluation.forecast(model,weights,cue,state,standard)[:,0]
            multi=evaluation.forecast(model,weights,cue,state,candidates)
            np.testing.assert_allclose(single,std[k,rows],rtol=0,atol=TWIN_ATOL_M)
            np.testing.assert_allclose(multi,cand[k,rows],rtol=0,atol=TWIN_ATOL_M)
            check.extend((single,multi))
        copies.append(check)
    for a,b in zip(*copies):
        np.testing.assert_array_equal(a,b)


def evaluate(job,p):
    seed,h,arch,m=job
    folder=HERE/"runs"/f"r{seed}"/f"{h}_{arch}_{m}"
    ck=folder/"step2400.pt"
    signature=provenance(ck, panel_path(seed))
    out=folder/FIT_OUTPUT
    if out.is_file():
        with np.load(out,allow_pickle=False) as prev:
            old=json.loads(str(prev["signature"]))
            if old==signature:
                validate(prev)
                return
            assert old==dict(signature,evaluator=INITIAL_EVALUATOR_SHA)
        archive=HERE/"runs"/"verification_history"/f"r{seed}"/folder.name/FIT_OUTPUT
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists():
            assert training.sha(archive)==training.sha(out)
        else:
            shutil.copyfile(out,archive)
    files=[folder.parent/f"{h}_{split}.npz" for split in ("train","val")]
    chk=torch.load(ck,map_location="cpu",weights_only=True)
    assert tuple(chk[k] for k in ("repeat","history","arch","method","update"))==(seed,h,arch,m,2400)
    assert chk["signature"]==[training.sha(path) for path in (Path(training.__file__),*files,HERE/"screen.json")]
    for path in files:
        with np.load(path,allow_pickle=False) as ds:
            assert not np.intersect1d(p["x"],ds["xs"]).size
            assert not np.intersect1d(p["y"],ds["ys"]).size
    model=training.load_model(ck)
    state=p["rest"]
    w=tuple(v.detach() for v in training.private_weights(model.graph,len(state)))
    cue=model.evidence(p["trace"],p["probe"])
    wp=evaluation.adapt(model,w,None,p["trace"],p["probe"],.01)
    cmds=pool(p)
    standard=[]; candidates=[]
    for weights,context in ((w,None),(wp,cue)):
        standard.append(evaluation.forecast(model,weights,context,state,p["standard_cmd"][:,None])[:,0])
        candidates.append(evaluation.forecast(model,weights,context,state,cmds))
    std,cand=np.stack(standard),np.stack(candidates)
    replay_twins(model,p,std,cand)
    data={k:p[k] for k in ("rule","x","y","block","strength_id","standard_truth","candidate_truth")}
    data.update(standard_prediction=std,candidate_prediction=cand,
                standard_error_mm=1000*np.linalg.norm(std-p["standard_truth"],axis=-1),
                candidate_error_mm=1000*np.linalg.norm(cand[:,:,1:]-p["candidate_truth"][:,1:],axis=-1).mean(-1),
                history=h,seed=seed,architecture=arch,method=m,test_seed=TEST_SEED,
                signature=json.dumps(signature,sort_keys=True),
                full_batch_twin_max_m=max(np.abs(z[:,::2]-z[:,1::2]).max() for z in (std,cand)),
                isolated_twin_equal=True,twin_audit_atol_m=TWIN_ATOL_M)
    if arch=="map":
        with np.load(files[0],allow_pickle=False) as ds:
            data["cue_train"]=model.evidence(ds["lower"],ds["probe"]).detach().numpy()
        data["cue_test"]=cue.detach().numpy()
    validate(data)
    worlds.save(out,**data)
    with np.load(out,allow_pickle=False) as reloaded: validate(reloaded)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true",help="Evaluate checkpoints as training completes.")
    parser.add_argument("--ready-only",action="store_true",help="Evaluate only currently complete fits.")
    args=parser.parse_args()
    torch.set_num_threads(1)
    panels={s:ensure_panel(s) for s in worlds.SEEDS}
    jobs=[(s,h,a,m) for s,h,(a,m) in itertools.product(worlds.SEEDS,worlds.HISTORIES,worlds.MODELS)]
    completed=0
    while jobs:
        waiting=[]
        for job in jobs:
            s,h,a,m=job
            checkpoint=panel_path(s).parent/f"{h}_{a}_{m}"/"step2400.pt"
            if not checkpoint.exists() and args.wait:
                waiting.append(job); continue
            if not checkpoint.exists() and args.ready_only: continue
            evaluate(job,panels[s])
            completed+=1
            print("Verified",*job,flush=True)
        jobs=waiting
        if jobs: time.sleep(10)
    print(f"Verified {completed}/60 predictions",flush=True)


if __name__=="__main__": main()

