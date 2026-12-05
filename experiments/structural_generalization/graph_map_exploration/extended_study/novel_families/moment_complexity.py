"""Test matched relationship frequencies with exactly zero full-grid covariance."""
import argparse
import json
import time
from data import ROOT,SEEDS,folder,authorize,np,panels
from novel_families.run import calc
from episodes import KS
import torch
import maps
BLOCKS=(1,2,4,8)
def rule(block,sign=None):
    pair=np.arange(8)
    if sign is None:sign=(-1)**(pair//(8//block))
    low=16+pair;high=24+pair
    mapping=np.full(32,-1);mapping[low]=np.where(sign>0,high,31-high)
    mapping[high]=np.where(sign>0,31-low,low)
    mapping[:16]=31-mapping[16:][::-1]
    assert np.array_equal(np.sort(mapping),np.arange(32));return mapping
def record(seed,r,design=None):
    c=[];y=[];targets=[];details=[]
    for n,f in (design if design is not None else [(n,rule(n)) for n in BLOCKS]):
        for flip in (False,True):
            idx=31-f if flip else f
            for v in (r["context_levels"],*r["target_levels"]):
                np.testing.assert_allclose(v,-v[::-1],rtol=0,atol=0)
                np.testing.assert_allclose(v@v[idx],0,rtol=0,atol=1e-13)
            targets.append(np.tile(idx,(4,1)))
            repval=[];repidx=[]
            for j in range(4):
                g=np.random.default_rng([43814001,seed,j]);x=r["context_xi"][j]
                random=g.integers(32,size=64);ok=g.random(64)<.75
                match=np.where(ok,idx[x],random);opp=np.where(ok,31-idx[x],random)
                vals=[];inds=[]
                for k in KS:
                    pr=g.permutation(k)
                    yy=np.stack((match[:k],match[:k][pr],random[:k],opp[:k]))
                    obs=r["context_r"][j][np.arange(k)[None],yy]
                    vals.append(np.pad(obs,((0,0),(0,64-k))));inds.append(np.pad(yy,((0,0),(0,64-k)),constant_values=-1))
                repval.append(vals);repidx.append(inds)
            c.append(repval);y.append(repidx)
        v=r["context_levels"];z=v[f];rho=.75
        conditional=np.full((32,32),(1-rho)/32);conditional[np.arange(32),f]+=rho
        mi=float((conditional*np.log2(32*conditional)).sum()/32)
        details.append(dict(blocks=n,cov=float(np.mean(v*z)),pearson=float(np.corrcoef(v,z)[0,1]),mi_bits=mi,
             absolute_response_map=np.abs(z).tolist(),positive_sign_changes=int((np.sign(z[16:-1])!=np.sign(z[17:])).sum()),
             positive_total_variation=float(np.abs(np.diff(z[16:])).sum())))
    y=np.array(y);c=np.array(c)
    for i in range(1,len(c)):
        np.testing.assert_array_equal(c[i,:,:,2],c[0,:,:,2])
    return dict(context_r=c,context_y=y,target_index=np.asarray(targets),stage=np.array(KS),blocks=np.array([d["blocks"] for d in details]),
                role=np.array(["matching","permuted","independent","opposite"])),details
def check_opportunities(src,h):
    with np.load(src/"targets.npz") as d:
        dist=np.linalg.norm(d["truth"]-d["goal"][:,None,None,None],axis=-1)*1000
    available=dist<=10
    rr=[]
    for i in range(len(h["target_index"])//2):
        block=int(h["blocks"][i])
        y=h["target_index"][2*i:2*i+2]
        button=available[np.arange(4)[None,:,None],np.arange(32)[None,None,:],y]
        reward=.75*button+.25*available.mean(2)[None]
        blind=reward.mean(0)
        if i:np.testing.assert_allclose(blind,first,rtol=0,atol=0)
        else:first=blind
        rr.append(dict(blocks=block,known_family_max=100*reward.max(-1).mean(),family_blind_max=100*blind.max(-1).mean(),
              available=100*(.75*button.any(-1).mean()+.25*available.any(-1).mean())))
    for field in ("known_family_max","family_blind_max","available"):
        np.testing.assert_allclose([a[field] for a in rr],rr[0][field],atol=1e-12,rtol=0)
    return rr
def run(job,courses=False):
    phase,seed=job;authorize(phase,seed)
    src=folder(phase,seed);out=ROOT/("complex_training_runs" if courses else "complex_runs")/phase/f"r{seed}";out.mkdir(parents=True,exist_ok=True)
    while not (src/"attention.npz").exists():time.sleep(10)
    r=panels._read(src/"representation.npz");h,diagnosis=record(seed,r)
    opportunity=check_opportunities(src,h)
    (out/"construction.json").write_text(json.dumps(dict(complexity=diagnosis,opportunity=opportunity),indent=1))
    ext={}
    if courses:
        fitted=ROOT/"diversity_runs"/phase/f"r{seed}"
        while not (fitted/"mixed.npz").exists():time.sleep(10)
        methods=("diverse","mixed")
        for name in methods:
            net=maps.NeuralMap("attention");net.load_state_dict(torch.load(fitted/(name+".pt"),map_location="cpu",weights_only=True));net.eval()
            ext[name]=net.probabilities
    else:
        settings=json.loads((src/"map_settings.json").read_text())["ordinary"]["kernel"]
        ext["kernel"]=lambda c,q,prior:maps.ordinary("kernel",settings,c,q,prior,r["edges"])
        ext["background"]=lambda c,q,prior:prior
        for name in ("set","attention"):
            net=maps.NeuralMap(name);net.load_state_dict(torch.load(src/(name+".pt"),map_location="cpu",weights_only=True));net.eval()
            ext[name]=net.probabilities
        methods=tuple(ext)
    calc(out,phase,seed,r,src/"targets.npz",methods,ext,h)
    for name in methods:
        with np.load(out/(("background_policy" if name=="background" else name)+".npz")) as d:
            c=d["choice"][:,:,:,2]
            np.testing.assert_array_equal(c,np.broadcast_to(c[0],c.shape))
            for field in ("lawful_hit","independent_hit","lawful_miss","independent_miss"):
                b=d[field][:,:,:,2].reshape(4,2,4,3,4,32).mean(axis=(1,2,4,5))
                np.testing.assert_allclose(b,np.broadcast_to(b[0],b.shape),rtol=0,atol=1e-11)
    print("verified complexity, covariance and common independent behavior",phase,seed,courses,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=("development","final"));a.add_argument("seed",type=int)
    a.add_argument("--training",action="store_true");q=a.parse_args();run((q.phase,q.seed),q.training)
