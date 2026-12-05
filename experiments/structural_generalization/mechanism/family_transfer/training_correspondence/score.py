"""Evaluate graph/readout crossings after source evidence pairing is manipulated."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import time
from fit import HERE, RAW, SEEDS, HIST, ckpt, path, sha, save, read, np, torch
from exact_fit import integrated_ckpt,review_boundary

sys.path.insert(0,str(HERE.parent/"planar_population"))
import experiment as pp

PANELS={"development":1,"confirmation":8}
BLOCKS={"development":2,"confirmation":4}
NS={"development":73263603,"confirmation":73263604}
CROSS=("native_native","native_broken","broken_native","broken_broken","plain_plain")
DONORS=("common_native","common_broken","broken_opposite","broken_independent")


class ConvertedResponse(torch.nn.Module):
    def __init__(self,host,donor):
        super().__init__()
        self.coef=donor.response.readout
        self.host=host.scale.values
        self.donor=donor.scale.values

    def forward(self,x,evidence):
        raw=x*self.host["input_std"]+self.host["input_mean"]
        norm=(raw-self.donor["input_mean"])/self.donor["input_std"]
        increment=self.coef(norm)*self.donor["delta_std"]
        result=increment/self.host["delta_std"]
        return result*evidence.reshape((-1,)+(1,)*(x.ndim-1))


def config():
    pp.RAW=RAW/"target"
    pp.NS=NS


def physical(job):
    phase,p,b=job
    review_boundary()
    config()
    if phase=="confirmation":
        import freeze
        freeze.check()
    for name,fn in (("public",pp.public),("physics",pp.physics)):
        if not pp.path(phase,p,b,name).is_file():fn(phase,p,b)
    print("physical",phase,p,b,flush=True)


def predict(phase,p,b,seed,models):
    config()
    loc=pp.path(phase,p,b,f"correspondence_r{seed}")
    if loc.exists():return
    d=read(pp.path(phase,p,b,"public"))
    weights={}
    state=np.broadcast_to(pp.sd.observe(d["rest"]),(16,6)).copy()
    bank=np.broadcast_to(d["bank"].reshape(-1,4,3),(16,96,4,3)).copy()
    fixed=np.broadcast_to(d["fixed"],(16,1,3)).copy()
    for h in HIST:
        for branch in ("native","broken","plain"):
            m=models[h,branch]
            private=tuple(w.detach() for w in m.initial(16))
            weights[h,branch]=pp.planar.planner.adapt(m,private,d["trace"],d["probe"],.01)
    records={}
    for h in HIST:
        sens=models[h,"native"].evidence(d["trace"],d["probe"])
        np.testing.assert_array_equal(sens.numpy(),models[h,"broken"].evidence(d["trace"],d["probe"]).numpy())
        np.testing.assert_array_equal(sens.numpy(),models["independent","native"].evidence(d["trace"],d["probe"]).numpy())
        records[h+"_cue"]=sens.numpy()
        for graph in ("native","broken","plain"):
            model=models[h,graph]
            w=weights[h,graph]
            zero=pp.planar.predict_bank(model,w,None,state,bank).reshape(16,3,32,2)
            fixed_zero=pp.planar.planner.forecasts(model,w,None,state,fixed)[:,0]
            records[f"{h}_{graph}_zero"]=zero
            records[f"{h}_{graph}_fixed_zero"]=fixed_zero
            native_response=model.response
            try:
                for readout in (("plain",) if graph=="plain" else ("native","broken")):
                    # The receiving graph and its private update are unchanged while substituting response weights.
                    if graph!="plain":
                        response=models[h,readout].response if readout!=graph else native_response
                        model.response=response
                        v=pp.planar.predict_bank(model,w,sens,state,bank).reshape(16,3,32,2)
                        q=pp.planar.planner.forecasts(model,w,sens,state,fixed)[:,0]
                    else:v,q=zero,fixed_zero
                    assert np.isfinite(v).all() and np.isfinite(q).all()
                    records[f"{h}_{graph}_{readout}"]=v
                    records[f"{h}_{graph}_{readout}_fixed"]=q
                    records[f"{h}_{graph}_{readout}_pick"]=np.linalg.norm(v-d["goals"][None,:,None],axis=-1).argmin(-1).astype("uint8")
            finally:model.response=native_response
        opposite=HIST[1-HIST.index(h)] if h!="independent" else h
        for key,host_history,donor_history,source in (("common_native","independent",h,"native"),
               ("common_broken","independent",h,"broken"),("broken_opposite",h,opposite,"native"),
               ("broken_independent",h,"independent","native")):
            host=models[host_history,"broken"]
            remapped=ConvertedResponse(host,models[donor_history,source])
            native_response=host.response
            try:
                host.response=remapped
                w=weights[host_history,"broken"]
                value=pp.planar.predict_bank(host,w,sens,state,bank).reshape(16,3,32,2)
                query=pp.planar.planner.forecasts(host,w,sens,state,fixed)[:,0]
            finally:host.response=native_response
            if donor_history==host_history:
                original=records[f"{host_history}_broken_{source}"]
                np.testing.assert_allclose(value,original,atol=2e-6,rtol=0)
            records[f"{h}_{key}"]=value
            records[f"{h}_{key}_fixed"]=query
            records[f"{h}_{key}_pick"]=np.linalg.norm(value-d["goals"][None,:,None],axis=-1).argmin(-1).astype("uint8")
    save(loc,**records)


def predictions(job):
    phase,seed=job
    if phase=="confirmation":
        import freeze
        freeze.check()
    from fit import learner
    config()
    deadline=time.monotonic()+4*3600
    def await_input(filename):
        while not filename.is_file():
            review_boundary()
            if time.monotonic()>deadline:raise TimeoutError(str(filename))
            time.sleep(4)
    folder=path(phase,seed)
    receipt=folder/"fit_receipt.json"
    await_input(receipt)
    digests=json.loads(receipt.read_text())["files"]
    models={}
    for h in HIST:
        for k in ("native","broken","plain"):
            file=integrated_ckpt(phase,seed,h) if k=="broken" else ckpt(phase,seed,h,k)
            assert sha(file)==digests[str(file.relative_to(folder))]
            models[h,k]=learner.load_model(file)
    for p in range(PANELS[phase]):
        for b in range(BLOCKS[phase]):
            review_boundary()
            await_input(pp.path(phase,p,b,"public"))
            predict(phase,p,b,seed,models)
        print("predictions",phase,seed,p,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=SEEDS)
    parser.add_argument("stage",choices=("physical","predictions"))
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.stage=="physical":
        fn=physical
        jobs=[(args.phase,p,b) for p in range(PANELS[args.phase]) for b in range(BLOCKS[args.phase])]
    else:
        fn=predictions;jobs=[(args.phase,s) for s in SEEDS[args.phase]]
    with ProcessPoolExecutor(args.workers) as pool:list(pool.map(fn,jobs))


if __name__=="__main__":main()
