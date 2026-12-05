"""Fit a common observation model and prepare a fixed set of possible physical responses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from data import ROOT,EXT,SEEDS,authorize,folder,np,panels
import sys
sys.path.insert(0,str(EXT/"physics"))
import mechanics,shared

def coords(common,states,commands):
    query=common.background.query
    chunks=[]
    for j in range(0,len(states),256):
        G,g,_,_=mechanics.grams(states[j:j+256],np.repeat(commands[j:j+256],8,axis=1),query["scale"])
        chunks.append(mechanics.infer(G,g,query))
    return np.concatenate(chunks)

def features(p):return np.column_stack((np.ones(len(p)),p,p*p,p*p*p))
def scalar(z,p,beta,direction,scale):
    return ((z-features(p)@beta)@direction)/scale
def response_lattice(p,pu,z,classes):
    # Average the nearest eight independently observed source responses in each residual bin.
    predictions=[];hist=[]
    for v in p:
        row=[]
        order=np.argsort(abs(pu-v),kind="stable")
        for b in range(16):row.append(z[order[classes[order]==b][:8]].mean(0))
        hist.append((np.bincount(classes[order[:128]],minlength=16)+.5)/136.)
        predictions.append(row)
    return np.asarray(predictions),np.asarray(hist)

def run(job):
    phase,seed=job;authorize(phase,seed);out=folder(phase,seed)
    file=out/"representation.npz"
    if file.is_file():return
    bg=panels._read(out/"background.npz")
    safe={k:bg[k] for k in ("trace","probe","commands","mixed_states")}
    common=shared.fit_shared_background(safe,seed,encoders=("raw_gnn",))
    # Store the common dynamics and probe weights without any evaluation observation.
    shared.save_history_map(out/"common.pt",shared.HistoryMap(common,safe,"mixed",seed,encoders=("raw_gnn",),fit_density=False))
    meta=panels._read(out/"metabank.npz")
    enc=common.encoders["raw_gnn"]
    p0=enc.predict(meta["trace"],meta["probe"])[:,0]
    pc=p0.mean();ps=p0.std();p=(p0-pc)/ps
    z=coords(common,meta["mixed_states"],meta["commands"])
    beta=np.linalg.lstsq(features(p),z,rcond=None)[0]
    resid=z-features(p)@beta
    _,sv,vt=np.linalg.svd(resid,full_matrices=False);d=vt[0]
    s=(resid@d).std();r=scalar(z,p,beta,d,s)
    edges=np.quantile(r,np.arange(1,16)/16);cz=np.searchsorted(edges,r)
    centers=np.array([r[cz==b].mean() for b in range(16)])
    hist=panels._read(out/"history.npz")
    cp=(enc.predict(hist["trace"],hist["probe"])[:,0]-pc)/ps
    n,L=hist["all_states"].shape[:2]
    st=hist["all_states"].reshape(n*L,25,8)
    cmd=np.repeat(hist["commands"],L,axis=0)
    zz=coords(common,st,cmd)
    cr=scalar(zz,np.repeat(cp,L),beta,d,s).reshape(4,64,L)
    target=panels._read(out/"targets.npz")
    trace=target["trace"].reshape(-1,9,8);probe=target["probe"].reshape(-1,8,4)
    target_p=(enc.predict(trace,probe)[:,0]-pc)/ps
    lat,prior=response_lattice(target_p,p,z,cz)
    cb=common.background;K=16
    pred=np.empty((4,32,K,32,3));guard=0
    for j in range(4):
        co=cb.coefficients(lat[j*32:(j+1)*32].reshape(-1,2))
        for b in range(0,len(co),32):
            q=np.broadcast_to(target["rest"][j],(32,8))
            bank=np.broadcast_to(target["menu"][j],(32,32,3,4))
            ep,c=mechanics.rollout(q,bank,co[b:b+32],cb.alpha,cb.floor);guard+=c
            pred[j].reshape(-1,32,3)[b:b+32]=ep
    assert np.isfinite(pred).all() and np.max(abs(pred))<5
    panels._save(file,dict(meta_p=p,meta_r=r,meta_z=z,meta_class=cz,meta_xi=meta["xi"],meta_yi=meta["yi"],
        meta_levels=meta["levels"],context_p=cp.reshape(4,64),context_r=cr,context_levels=hist["levels"],
        context_xi=hist["xi"].reshape(4,64),target_p=target_p.reshape(4,32),target_levels=target["levels"],
        prior=prior.reshape(4,32,16),predicted=pred,edges=edges,centers=centers,pc=pc,ps=ps,direction=d,
        beta=beta,residual_sd=s,top_residual_fraction=sv[0]**2/np.sum(sv**2),floors=guard))
    print("represented",phase,seed,"first residual axis fraction",sv[0]**2/np.sum(sv**2),"guards",guard,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=SEEDS);a.add_argument("--workers",type=int,default=1);args=a.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:list(ex.map(run,[(args.phase,s) for s in SEEDS[args.phase]]))
