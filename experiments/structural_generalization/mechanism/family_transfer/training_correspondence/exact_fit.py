"""Integrate over the full reference-load distribution for EACH source episode."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
import shutil
import time
from fit import HERE,RAW,EXP,SEEDS,HIST,path,save,read,sha,rel,sd,learner,np,torch,ckpt,donors


def review_boundary():
    while (HERE/"PAUSE").is_file():time.sleep(5)


def panel(phase,seed):
    rel.ROOT=RAW/phase
    rel.prepare(seed)
    folder=path(phase,seed)
    dest=folder/"counterfactual_probes.npz"
    if dest.exists():return
    data=read(folder/"direct_train.npz")
    from worlds import release
    rest=np.stack([release(q) for q in data["lower"][:,0,:3]])
    records=[]
    for x in data["xs"]:
        # The source inertia world uses no spring anchor; source test below independently checks every native event.
        w=sd.world("inertia",x,0.,rest[0])
        records.append(sd.recording([w],rest,data["probe"][:,0]))
    traces=np.stack(records,axis=1)
    maximum=np.max(np.abs(traces[np.arange(len(rest)),data["xid"]]-data["lower"]))
    assert maximum<1e-11,maximum
    fixed_x,fixed_d=donors(seed)
    mivalues={}
    for h in HIST:
        other=read(folder/(h+"_train.npz"))
        np.testing.assert_array_equal(fixed_x,other["xid"])
        np.testing.assert_array_equal(other["lower"],data["lower"])
        np.testing.assert_array_equal(other["probe"],data["probe"])
        counts=np.bincount(256*fixed_x+16*other["yid"]+fixed_d,minlength=16**3).reshape(16,16,16)
        assert (counts.sum(1)==4).all() and (counts.sum(0)==4).all()
        tot=counts.sum(axis=(1,2),keepdims=True)
        exp=counts.sum(axis=1,keepdims=True)*counts.sum(axis=2,keepdims=True)/tot
        use=counts>0
        mivalues[h]=float(np.sum(counts[use]/1024*np.log2(counts[use]/exp[use])))
    save(dest,lower=traces,levels=data["xs"],actual_xid=data["xid"],probe=data["probe"],
         fixed_donor=fixed_d,native_max=maximum,failed_donor_mi=np.array([mivalues[h] for h in HIST]))
    print(phase,seed,"source pulse bank",maximum,mivalues,flush=True)


def integrated_ckpt(phase,seed,h):
    return path(phase,seed)/f"{h}_map_supervised_integrated"/"step2400.pt"


def moments(model,bank):
    d=bank["lower"]
    cmd=np.broadcast_to(bank["probe"][:,None],(len(d),16,8,3))
    e=model.evidence(d.reshape(-1,9,6),cmd.reshape(-1,8,3)).reshape(-1,16)
    return e.mean(1),e.var(1,unbiased=False),e


def loss(model,prepared,rows,meta):
    xa,ya,xb,yb,group=prepared
    m,var=group
    xa,ya,xb,yb=xa[rows],ya[rows],xb[rows],yb[rows]
    theta=model.initial(len(xa))
    after=model.update(theta,xa,ya,learner.FIRST_RATE,meta=meta)
    support=(model.predict(xa,theta)-ya).square().mean()
    readout=model.response.readout(xb)
    uncertainty=var[rows,None,None]*readout.square()
    def expectation(weights):
        return ((model.predict(xb,weights,m[rows])-yb).square()+uncertainty).mean()
    return support,expectation(theta),expectation(after)


def identity(model,data,bank,prepare):
    # Test against all literal physical responses at nonzero independently learned weights.
    xa,ya,xb,yb,_=prepare(model,data)
    mu,var,e=moments(model,bank)
    idx=np.arange(7)*41+9
    _,analytic,_=loss(model,(xa,ya,xb,yb,(mu,var)),idx,False)
    theta=model.initial(len(idx))
    direct=torch.stack([(model.predict(xb[idx],theta,e[idx,j])-yb[idx]).square().mean() for j in range(16)]).mean()
    parameters=tuple(model.graph.parameters())+tuple(model.response.parameters())
    ga=torch.autograd.grad(analytic,parameters)
    gb=torch.autograd.grad(direct,parameters)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(analytic,direct,rtol=1e-6,atol=1e-6)
    return dict(loss_error=float(abs(analytic.detach()-direct.detach())),
                gradient_error=max(float(torch.max(abs(a-b))) for a,b in zip(ga,gb)))


def run(job):
    phase,seed=job
    if phase=="confirmation":
        import freeze
        freeze.check()
    started=time.monotonic()
    panel(phase,seed)
    folder=path(phase,seed)
    bank=read(folder/"counterfactual_probes.npz")
    orig_p,orig_f,orig_loss=learner.prepare,learner.fit_folder,learner.batch_losses
    audits={}
    for h in HIST:
        for arch in ("map","graph"):
            review_boundary()
            learner.train_fit(RAW/phase,seed,h,arch,"supervised")
        model=learner.load_model(ckpt(phase,seed,h,"native"))
        audits[h]=identity(model,learner.read_sequences(folder/f"{h}_train.npz"),bank,orig_p)
        def new_folder(*args):
            f=orig_f(*args)
            return f.with_name(f.name+"_integrated")
        def new_prepare(model,study):
            values=orig_p(model,study)
            if len(study["lower"])!=1024:return values
            mean,var,_=moments(model,bank)
            return (*values[:-1],(mean,var))
        def new_loss(model,prepared,rows,meta):
            return loss(model,prepared,rows,meta) if isinstance(prepared[-1],tuple) else orig_loss(model,prepared,rows,meta)
        learner.fit_folder,learner.prepare,learner.batch_losses=new_folder,new_prepare,new_loss
        review_boundary()
        try:learner.train_fit(RAW/phase,seed,h,"map","supervised")
        finally:learner.fit_folder,learner.prepare,learner.batch_losses=orig_f,orig_p,orig_loss
        paths=[ckpt(phase,seed,h,"native"),integrated_ckpt(phase,seed,h),ckpt(phase,seed,h,"plain")]
        logs=[]
        for ck in paths:
            with (ck.parent/"history.csv").open(newline="") as log:logs.append([r["episodes"] for r in csv.DictReader(log)])
        assert len(logs[0])==2400 and logs[0]==logs[1]==logs[2]
        a,b=[torch.load(k,weights_only=True) for k in paths[:2]]
        assert a["signature"]==b["signature"] and a["calibration"]==b["calibration"]
        for k in a["scale"]:np.testing.assert_array_equal(a["scale"][k],b["scale"][k])
        assert a["update"]==b["update"]==2400
        print(phase,seed,h,"exact and original fits",round(time.monotonic()-started,1),flush=True)
    inputs={str(p.relative_to(folder)):sha(p) for p in folder.rglob("*") if p.is_file() and p.name!="fit_receipt.json"}
    temporary=folder/"fit_receipt.tmp"
    temporary.write_text(json.dumps(dict(files=inputs,analytic_checks=audits,seconds=time.monotonic()-started),indent=1))
    temporary.replace(folder/"fit_receipt.json")


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("phase",choices=SEEDS)
    arg.add_argument("--workers",type=int,default=2)
    o=arg.parse_args();root=RAW/o.phase
    root.mkdir(parents=True,exist_ok=True)
    screen=EXP/"interception_transfer"/"runs"/"reliability"/"screen.json"
    if not (root/"screen.json").exists():shutil.copyfile(screen,root/"screen.json")
    assert sha(screen)==sha(root/"screen.json")
    with ProcessPoolExecutor(o.workers) as pool:list(pool.map(run,[(o.phase,s) for s in SEEDS[o.phase]]))
