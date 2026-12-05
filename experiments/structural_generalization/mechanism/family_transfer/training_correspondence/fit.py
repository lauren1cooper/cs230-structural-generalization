"""Train native and controlled-source planar maps on exactly the same motor supervision."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[name]="1"
import argparse
import hashlib
import json
import shutil
import sys
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[2]
EXP=STUDY.parent
os.environ["PLANAR_SOURCE"]=str(EXP/"action_map_transfer")
sys.path.insert(0,str(EXP/"interception_transfer"))
import reliability as rel
import numpy as np
import torch
learner,sd=rel.learner,rel.sd
RAW=HERE/"raw"
SEEDS={"development":(73263601,73263602),"confirmation":tuple(range(73263611,73263623))}
HIST=rel.HISTORIES
FORM=("native","broken","plain")
torch.set_num_threads(1)


def path(phase,seed):
    return RAW/phase/"runs"/f"r{seed}"


def save(file,**data):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(".tmp")
    with tmp.open("wb") as out:np.savez_compressed(out,**data)
    tmp.replace(file)


def read(file):
    with np.load(file) as z:return dict(z)


def sha(file):
    with file.open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()


def ckpt(phase,seed,h,condition):
    arch="graph" if condition=="plain" else "map"
    suffix="_broken" if condition=="broken" else ""
    return path(phase,seed)/f"{h}_{arch}_supervised{suffix}"/"step2400.pt"


def donors(seed):
    original=np.random.default_rng([rel.SEED_NAMESPACES["train"],seed,0])
    _=original.uniform(.05,.95,8)
    xs=original.permutation(np.repeat(np.arange(16),64))
    _=original.permutation(16)
    assign=np.empty_like(xs)
    rr=np.random.default_rng([73263605,seed])
    rows,cols,values=(rr.permutation(16) for _ in range(3))
    for x in range(16):
        positions=original.permutation(np.flatnonzero(xs==x))
        assign[positions]=values[(rows[x]+cols[np.arange(64)%16])%16]
    return xs,assign


def collect(phase,seed):
    folder=path(phase,seed)
    dest=folder/"donor.npz"
    rel.ROOT=RAW/phase
    rel.prepare(seed)
    if dest.exists():return
    records=[read(folder/(h+"_train.npz")) for h in HIST]
    xs,d=donors(seed)
    for data in records:
        np.testing.assert_array_equal(xs,data["xid"])
        for grid in (xs,data["yid"]):
            counts=np.bincount(16*d+grid,minlength=256).reshape(16,16)
            assert (counts==4).all()
        np.testing.assert_array_equal(records[0]["lower"],data["lower"])
    base=records[0]
    # Recreate the real source reset from its observable three joint angles for a diagnostic re-run.
    q=base["lower"][:,0,:3]
    from worlds import release
    initial=np.stack([release(row) for row in q])
    donor_traces=[];original=[]
    for i in range(0,len(q),16):
        sl=slice(i,i+16)
        cmd=base["probe"][sl,0]
        for levels,destination in ((d,donor_traces),(xs,original)):
            worlds=[sd.world("inertia",base["xs"][j],0.,s) for j,s in zip(levels[sl],initial[sl])]
            destination.append(sd.recording(worlds,initial[sl],cmd))
    original=np.concatenate(original)
    np.testing.assert_allclose(original,base["lower"],rtol=0,atol=1e-11)
    save(dest,lower=np.concatenate(donor_traces),probe=base["probe"],real_xid=xs,donor_xid=d,
        native_resimulation_max=np.max(np.abs(original-base["lower"])))
    print(phase,seed,"source + donor",flush=True)


def train(job):
    phase,seed=job
    if phase=="confirmation":
        import freeze
        freeze.check()
    start=time.monotonic()
    collect(phase,seed)
    folder=path(phase,seed)
    donor=read(folder/"donor.npz")
    original_prepare,original_folder=learner.prepare,learner.fit_folder
    for h in HIST:
        for branch in FORM:
            if branch=="broken":
                def broken_folder(*args):
                    base=original_folder(*args)
                    return base.with_name(base.name+"_broken")
                def broken_prepare(model,data):
                    z=original_prepare(model,data)
                    if len(data["lower"])!=1024:return z
                    evidence=model.evidence(donor["lower"],donor["probe"])
                    return (*z[:-1],evidence)
                learner.prepare,learner.fit_folder=broken_prepare,broken_folder
            try:
                arch="graph" if branch=="plain" else "map"
                learner.train_fit(RAW/phase,seed,h,arch,"supervised")
            finally:
                learner.prepare,learner.fit_folder=original_prepare,original_folder
        print(phase,seed,h,"trained",round(time.monotonic()-start,1),flush=True)
    for h in HIST:
        a=torch.load(ckpt(phase,seed,h,"native"),weights_only=True)
        b=torch.load(ckpt(phase,seed,h,"broken"),weights_only=True)
        assert a["signature"]==b["signature"] and a["calibration"]==b["calibration"]
        for k in a["scale"]:
            np.testing.assert_array_equal(a["scale"][k],b["scale"][k])
        for branch in FORM:
            p=ckpt(phase,seed,h,branch)
            data=torch.load(p,weights_only=True)
            assert data["update"]==2400 and data["method"]=="supervised"
        folders=[ckpt(phase,seed,h,k).parent for k in FORM]
        import csv
        minibatches=[]
        for f in folders:
            with (f/"history.csv").open(newline="") as s:minibatches.append([r["episodes"] for r in csv.DictReader(s)])
        assert len(minibatches[0])==2400 and all(minibatches[0]==z for z in minibatches[1:])
    files={str(p.relative_to(folder)):sha(p) for p in folder.rglob("*") if p.is_file() and p.name!="fit_receipt.json"}
    (folder/"fit_receipt.json").write_text(json.dumps(dict(files=files,seconds=time.monotonic()-start),indent=1))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("phase",choices=SEEDS)
    arg.add_argument("--workers",type=int,default=2)
    options=arg.parse_args()
    root=RAW/options.phase
    root.mkdir(parents=True,exist_ok=True)
    screen=EXP/"interception_transfer"/"runs"/"reliability"/"screen.json"
    if not (root/"screen.json").exists():shutil.copyfile(screen,root/"screen.json")
    assert sha(screen)==sha(root/"screen.json")
    with ProcessPoolExecutor(options.workers) as pool:
        list(pool.map(train,[(options.phase,s) for s in SEEDS[options.phase]]))


if __name__=="__main__":main()
