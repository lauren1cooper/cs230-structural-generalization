"""Generate public planar inputs and frozen forecasts, then score their physical branches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[env] = "1"
HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[2]
sys.path.insert(0,str(STUDY))
import planar_practice as planar
import numpy as np
import torch

torch.set_num_threads(1)
arm = planar.design.arm
sd = planar.sd
ANGLES = (0,-30,30)
NS = {"development":73262901,"confirmation":73262902}
FITS = {"development":(101,202),"confirmation":(101,202,303,404,505)}
COUNTS = {"development":(1,2),"confirmation":(8,4)}
HISTORIES = ("direct","reverse","independent")
ARCHES = ("map","graph")
RAW = HERE/"raw"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


def read(path):
    with np.load(path) as f:
        return dict(f)


def path(phase,panel,block,name):
    return RAW/phase/f"p{panel}_b{block}"/(name+".npz")


def weights():
    diagonal = np.eye(16)
    w = np.stack([(.75*diag+.25/16) for diag in (diagonal,diagonal[::-1])])
    np.testing.assert_array_equal(w.sum(2),np.ones((2,16)))
    np.testing.assert_array_equal(w.sum(1),np.ones((2,16)))
    return w


def public(phase,panel,block):
    rng=lambda stream:np.random.default_rng([NS[phase],panel,block,stream])
    init,rest,upward = arm.starts(rng(0),bool(block%2))
    magnitude = (np.arange(8)+rng(1).uniform(.05,.95,8))/8
    levels = np.sort(np.r_[-magnitude, magnitude])
    np.testing.assert_array_equal(-levels[::-1],levels)
    angles, amps = arm.innovations(rng(2))
    goals = arm.tip(rest[1:4])+.1*np.column_stack([np.sin(np.radians(ANGLES)),np.cos(np.radians(ANGLES))])
    np.testing.assert_allclose(goals[0],upward,atol=1e-14,rtol=0)
    banks = np.stack([planar.design.library(init,rest,g,angles,amps)[4] for g in goals])
    motor = arm.right(init[None,1:4])
    trace = []
    for x in levels:
        simulator = arm.World("inertia",x,0.,init[4:6])
        record = np.concatenate([init[None],simulator.move(init,motor)[0]])
        trace.append(arm.observe(record))
    probe = np.broadcast_to(motor,(16,8,3)).copy()
    fixed = sd.fixed_query(rest,upward)
    save(path(phase,panel,block,"public"),init=init,rest=rest,goals=goals,
         bank=banks,levels=levels,trace=np.stack(trace),probe=probe,fixed=fixed,angles=angles,amps=amps)


def fitpath(seed,arch,history):
    return planar.CHECKPOINTS/f"r{seed}"/f"{history}_{arch}_supervised"/"step2400.pt"


def predict(phase,panel,block,seed):
    p = read(path(phase,panel,block,"public"))
    all_torques = p["bank"].reshape(-1,4,3)
    input_state = np.broadcast_to(sd.observe(p["rest"]),(16,6)).copy()
    query = np.broadcast_to(p["fixed"],(16,1,3)).copy()
    bank = np.broadcast_to(all_torques,(16,*all_torques.shape)).copy()
    records = {}
    for arch in ARCHES:
        for h in HISTORIES:
            ckpt = fitpath(seed,arch,h)
            source = planar.CHECKPOINTS/f"r{seed}"/f"{h}_train.npz"
            with np.load(source) as d:
                assert np.intersect1d(p["levels"],d["xs"]).size==0
            model = planar.load_model(ckpt)
            initial = tuple(w.detach() for w in model.initial(16))
            updated = planar.planner.adapt(model,initial,p["trace"],p["probe"],.01)
            cue = model.evidence(p["trace"],p["probe"])
            key = f"{arch}_{h}"
            records[key+"_cue"] = np.asarray(cue) if cue is not None else np.zeros(16)
            forecasts, fixed = [], []
            for i,readout in enumerate((None,cue)):
                if i and readout is None:
                    forecasts.append(forecasts[0])
                    fixed.append(fixed[0])
                else:
                    seq = planar.predict_bank(model,updated,readout,input_state,bank)
                    forecasts.append(seq.reshape(16,3,32,2))
                    fixed.append(planar.planner.forecasts(model,updated,readout,input_state,query)[:,0])
            records[key+"_pred"]=np.array(forecasts)
            records[key+"_fixed"]=np.array(fixed)
            pred=np.array(forecasts)
            assert np.isfinite(pred).all()
            picks=np.linalg.norm(pred-p["goals"][None,None,:,None],axis=-1).argmin(-1)
            records[key+"_picks"]=picks.astype("uint8")
    save(path(phase,panel,block,f"r{seed}"),**records)


def physics(phase,panel,block):
    p=read(path(phase,panel,block,"public"))
    torques=p["bank"].reshape(-1,4,3)
    pools=np.zeros((16,16,3,32,2))
    fixed=np.zeros((16,16,2))
    for i,x in enumerate(p["levels"]):
        for j,y in enumerate(p["levels"]):
            world=arm.World("inertia",x,y,p["init"][4:6])
            end=planar.design.execute(world,p["rest"],torques)
            pools[i,j]=arm.tip(end[:,1:4]).reshape(3,32,2)
            fixed[i,j]=arm.tip(world.move(p["rest"],p["fixed"][None])[0,-1,1:4])
    assert np.isfinite(pools).all()
    save(path(phase,panel,block,"physics"),truth=pools,fixed_truth=fixed)


def signatures():
    deps=[Path(__file__),HERE/"analysis.py",HERE/"PROTOCOL.md",HERE/"PRELOCK_ADDITION.md", Path(planar.__file__),
          Path(planar.planner.__file__),Path(planar.design.__file__),Path(arm.__file__),
          Path(sd.__file__),STUDY.parent/"interception_transfer"/"reliability.py",
          planar.LOCK,STUDY/"planar_sequence_lock.json",STUDY/"planar_sequence_confirmation.json"]
    deps.extend(Path(sys.modules[n].__file__) for n in ("learner","models","compare","evaluate_map"))
    cp=json.loads(planar.LOCK.read_text())["checkpoints"]
    for s in FITS["confirmation"]:
        for h in HISTORIES:
            deps.append(planar.CHECKPOINTS/f"r{s}"/f"{h}_train.npz")
            for a in ARCHES:
                f=fitpath(s,a,h)
                assert sha(f)==cp[f"{s}/{h}_{a}_supervised"]
                deps.append(f)
    return {os.path.relpath(f,HERE):sha(f) for f in deps}


def run_one(job):
    phase,p,b=job
    start=time.monotonic()
    for name,call in [("public",lambda:public(phase,p,b))]+[
        (f"r{s}",lambda s=s:predict(phase,p,b,s)) for s in FITS[phase]]+[
        ("physics",lambda:physics(phase,p,b))]:
        if not path(phase,p,b,name).is_file():
            before=time.monotonic()
            call()
            print(phase,p,b,name,round(time.monotonic()-before,2),flush=True)
    names=("public","physics",*(f"r{s}" for s in FITS[phase]))
    files={f"{name}.npz":sha(path(phase,p,b,name)) for name in names}
    receipt=path(phase,p,b,"public").parent/"receipt.json"
    record=dict(files=files,elapsed_s=time.monotonic()-start,utc=datetime.now(timezone.utc).isoformat())
    if receipt.exists():
        assert files==json.loads(receipt.read_text())["files"]
    else:
        receipt.write_text(json.dumps(record,indent=1))
    return record["elapsed_s"]


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=(*NS,"lock"))
    cli.add_argument("--workers",type=int,choices=(1,2),default=1)
    args=cli.parse_args()
    lock=HERE/"lock.json"
    if args.phase=="lock":
        with lock.open("x") as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),files=signatures(),
               development=sha(HERE/"effects_development.json"),namespaces=NS,counts=COUNTS,
               fits=FITS,primary_confidence=.975),f,indent=1)
    else:
        if args.phase=="confirmation":
            assert signatures()==json.loads(lock.read_text())["files"]
        nposes,blocks=COUNTS[args.phase]
        jobs=[(args.phase,p,b) for p in range(nposes) for b in range(blocks)]
        if args.workers==1:
            for job in jobs:run_one(job)
        else:
            with ProcessPoolExecutor(args.workers) as pool:list(pool.map(run_one,jobs))
