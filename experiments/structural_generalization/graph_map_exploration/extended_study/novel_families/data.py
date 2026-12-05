"""Physical observations, common menus and disjoint random namespaces for previously unseen laws."""
from pathlib import Path
import os
for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[env]="1"
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent;EXT=ROOT.parent
sys.path.insert(0,str(EXT))
from corpus import panels,physics,worlds,rollout_sequence,retained_path
from sequence_reach import common_library
SEEDS={"development":range(351101,351105),"qualification":range(352101,352105),"final":range(353101,353113)}
def authorize(phase,seed):
    if seed not in SEEDS[phase]:raise ValueError("Unknown repeated cohort")
    if phase=="final" and not (ROOT/"FINAL.md").exists():raise ValueError("Separate follow-up final not released")
def folder(phase,s):return ROOT/"runs"/phase/f"r{s}"
def rng(seed,stream):return np.random.default_rng([41390101,seed,stream])
def levels(gen,L):
    half=L//2;p=(np.arange(half)+gen.uniform(.06,.94,half))/half
    return np.r_[-p[::-1],p]
def public(gen,n):
    ini,rest,goal=worlds.bases(gen,n,False)
    bank=np.empty((n,3,4))
    grid=gen.integers(16,size=n);slot=gen.integers(2,size=n)
    draws=gen.integers(2**30,size=((n+127)//128,3))
    for k,d in enumerate(draws):
        ix=slice(k*128,(k+1)*128)
        bank[ix]=retained_path(rest[ix],goal[ix],grid[ix],slot[ix],d)
    probe=worlds.motor(ini,worlds.X)
    return dict(initial=ini,rest=rest,goal=goal,commands=bank,grid=grid,slot=slot,draws=draws,
                probe=np.broadcast_to(probe[:,None],(n,8,4)).copy())
def simulate_rows(pub,x,y):
    path=rollout_sequence(pub["rest"],pub["commands"],x,y,full=True)
    return np.concatenate((pub["rest"][:,None],path),axis=1)
def source_bank(gen,L):
    n=4*L*L
    p=public(gen,n);level=levels(gen,L)
    ii,jj=np.indices((L,L))
    xi=np.repeat(ii.ravel(),4);yi=np.repeat(jj.ravel(),4)
    perm=gen.permutation(n);xi=xi[perm];yi=yi[perm]
    states=simulate_rows(p,level[xi],level[yi])
    trace=worlds.record(p["initial"],p["probe"][:,0],level[xi],np.zeros(n))
    return dict(**p,levels=level,xi=xi,yi=yi,trace=trace,mixed_states=states)
def history_bank(gen):
    draws,K,L=4,64,32
    n=draws*K;p=public(gen,n);lev=levels(gen,L)
    xi=np.stack([gen.permutation(np.tile(np.arange(L),2)) for _ in range(draws)]).ravel()
    trace=worlds.record(p["initial"],p["probe"][:,0],lev[xi],np.zeros(n))
    raw=rollout_sequence(p["rest"][:,None],p["commands"][:,None],lev[xi,None],lev[None,:],full=True)
    rest=np.broadcast_to(p["rest"][:,None,None],(n,L,1,8))
    states=np.concatenate((rest,raw),axis=2)
    return dict(**p,trace=trace,levels=lev,xi=xi,all_states=states)
def targets(gen):
    ini,rest,goal=worlds.bases(gen,4,True)
    menus=[];strength=[];truth=[];probes=[];traces=[];design_draws=[]
    for j in range(4):
        ds=gen.integers(2**30,size=3);design_draws.append(ds)
        bank=common_library(rest[j],goal[j],ds,3)[3];menus.append(bank)
        val=levels(gen,32);strength.append(val);motor=worlds.motor(ini[j],worlds.X)
        probes.append(np.broadcast_to(motor,(32,8,4)).copy())
        traces.append(worlds.record(np.broadcast_to(ini[j],(32,8)),np.broadcast_to(motor,(32,4)),val,np.zeros(32)))
        ends=[]
        for x in np.array_split(val,8):
            ends.append(rollout_sequence(rest[j],bank[None,None],x[:,None,None],val[None,:,None]))
        truth.append(np.concatenate(ends))
    return dict(initial=ini,rest=rest,goal=goal,menu=np.stack(menus),levels=np.stack(strength),truth=np.stack(truth),
                trace=np.stack(traces),probe=np.stack(probes),draws=np.stack(design_draws),posture=np.arange(4)%2)
def make(job):
    phase,seed=job;authorize(phase,seed);out=folder(phase,seed)
    out.mkdir(parents=True,exist_ok=True)
    for name,stream,f in (("background",100,lambda g:source_bank(g,16)),("metabank",200,lambda g:source_bank(g,32)),
                          ("history",300,history_bank),("targets",400,targets)):
        path=out/f"{name}.npz"
        if not path.exists():panels._save(path,f(rng(seed,stream)))
        print("novel",phase,seed,name,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=SEEDS);p.add_argument("--workers",type=int,default=1);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:list(ex.map(make,[(a.phase,s) for s in SEEDS[a.phase]]))
