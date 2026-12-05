"""Smooth conditional maps trained by held-out source likelihood, with and without outlier reweighting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import time
from data import ROOT,SEEDS,authorize,folder,np,panels
from episodes import KS,meta_examples
from maps import gaussian,loss
from novel_families.run import calc
def matern(delta,length):
    s=np.sqrt(3)*np.abs(delta)/length
    return (1+s)*np.exp(-s)
def probabilities(kind,params,c,q,prior,edges):
    length,sigma,mix=params
    x=c[:,:,0];y=c[:,:,1];n,k=x.shape
    K=matern(x[:,:,None]-x[:,None,:],length)
    kstar=matern(q[:,:,None]-x[:,None,:],length)
    weight=np.ones_like(y);eye=np.broadcast_to(np.eye(k),(n,k,k));idx=np.arange(k)
    numer=1./np.sqrt(2*np.pi)
    for step in range(3 if kind=="robust_gp" else 1):
        A=K.copy();A[:,idx,idx]+=sigma**2/weight+1e-7
        inv=np.linalg.solve(A,eye)
        alpha=(inv@y[...,None])[...,0]
        if kind=="robust_gp" and step<2:
            floor=sigma**2
            v=1/np.diagonal(inv,axis1=1,axis2=2)
            residual=alpha*v
            var=np.maximum(floor,v-sigma**2/weight+floor)
            good=(1-mix)*np.exp(-.5*residual**2/var)/np.sqrt(var)
            broad=mix*np.exp(-.5*y*y)
            weight=np.maximum(.05,good/(good+broad+1.e-12))
    mu=(kstar@alpha[...,None])[...,0]
    v=np.maximum(0,1-((kstar@inv)*kstar).sum(-1))+sigma**2
    return (1-mix)*gaussian(edges,mu,np.sqrt(v))+mix*prior

def run(job):
    phase,seed=job;authorize(phase,seed)
    out=folder(phase,seed)
    while not (out/"representation.npz").exists():time.sleep(8)
    r=panels._read(out/"representation.npz");fp=out/"gp_settings.json"
    if fp.exists():configs=json.loads(fp.read_text())["selected"]
    else:
        valid={k:meta_examples(r,seed,96,k,True) for k in KS}
        params=list(itertools.product((.25,.6,1.25),(.15,.4),(.15,.35)))
        record={};configs={}
        for m in ("gp","robust_gp"):
            scores=[]
            for a in params:
                scores.append([float(loss(probabilities(m,a,c,q,pr,r["edges"]),y)) for c,q,y,pr in valid.values()])
            configs[m]=params[int(np.mean(scores,axis=1).argmin())];record[m]=scores
        fp.write_text(json.dumps(dict(search=params,scores=record,selected=configs),indent=1))
    methods={m:(lambda c,q,p,m=m:probabilities(m,configs[m],c,q,p,r["edges"])) for m in configs}
    calc(out,phase,seed,r,out/"targets.npz",tuple(methods),external=methods)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=SEEDS);p.add_argument("--workers",type=int,default=1);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(run,[(a.phase,s) for s in SEEDS[a.phase]]))

