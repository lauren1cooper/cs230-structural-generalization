"""Compare histories from families with controlled numbers of independent hidden sign choices."""
import json
import time
from data import ROOT,folder,authorize,np,panels
from moment_complexity import rule,record,check_opportunities,BLOCKS
from episodes import KS
from novel_families.run import calc
from scipy.special import expit
import torch
import maps
def group(index,blocks):
    mag=np.where(index<16,15-index,index-16)
    return (mag%8)//(8//blocks)
def oracle(src,r,h):
    target=panels._read(src/"targets.npz")
    dist=np.linalg.norm(target["truth"]-target["goal"][:,None,None,None],axis=-1).reshape(128,32,32)*1000
    hits=(dist<=10).astype(float);x=np.tile(np.arange(32),4)
    plus=rule(1,np.ones(8,dtype=int));minus=31-plus;q=np.arange(128)
    pp=hits[q,plus[x]];pm=hits[q,minus[x]];p0=hits.mean(1)
    dp=dist[q,plus[x]];dm=dist[q,minus[x]];d0=dist.mean(1)
    ans={k:[] for k in ("choice","lawful_miss","independent_miss","lawful_hit","independent_hit","covered","informative","true_sign_posterior")}
    for f,law in enumerate(h["target_index"]):
        block=h["blocks"][f//2]
        gt=law.reshape(128);isplus=gt==plus[x]
        vals={k:[] for k in ans}
        for j in range(4):
            xi=r["context_xi"][j]
            bysize={k:[] for k in ans}
            for ki,k in enumerate(KS):
                cx=xi[:k];groups=group(cx,block);targetgroup=group(x,block)
                rolevals={k:[] for k in ans}
                for role in range(4):
                    cy=h["context_y"][f,j,ki,role,:k]
                    yes=cy==plus[cx];no=cy==minus[cx]
                    delta=(yes.astype(float)-no)*np.log((.75+.25/32)/(.25/32))
                    logits=np.bincount(groups,weights=delta,minlength=block)
                    weight=expit(logits[targetgroup])[:,None]
                    hit=.75*(weight*pp+(1-weight)*pm)+.25*p0
                    mean=.75*(weight*dp+(1-weight)*dm)+.25*d0
                    ch=np.where(hit>=hit.max(1,keepdims=True)-1e-12,mean,np.inf).argmin(-1)
                    lc=dist[q,gt,ch];ic=d0[q,ch]
                    values=dict(choice=ch,lawful_miss=lc,independent_miss=ic,lawful_hit=lc<=10,independent_hit=p0[q,ch],
                      covered=np.bincount(groups,minlength=block)[targetgroup]>0,
                      informative=np.bincount(groups,weights=yes|no,minlength=block)[targetgroup]>0,
                      true_sign_posterior=np.where(isplus,weight[:,0],1-weight[:,0]))
                    for key,v in values.items():rolevals[key].append(v.reshape(4,32))
                for key,v in rolevals.items():bysize[key].append(v)
            for key,v in bysize.items():vals[key].append(v)
        for key,v in vals.items():ans[key].append(v)
    return {k:np.array(v) for k,v in ans.items()}
def run(job):
    phase,seed=job;authorize(phase,seed)
    src=folder(phase,seed);out=ROOT/"bits_runs"/phase/f"r{seed}";out.mkdir(parents=True,exist_ok=True)
    while not (src/"attention.npz").exists():time.sleep(10)
    r=panels._read(src/"representation.npz")
    gen=np.random.default_rng([43815001,seed]);draws=gen.choice([-1,1],(4,8))
    des=[]
    for b in BLOCKS:
        for row in draws:
            signs=row[np.arange(8)//(8//b)*(8//b)]
            des.append((b,rule(b,signs)))
    h,details=record(seed,r,des)
    info=check_opportunities(src,h)
    (out/"construction.json").write_text(json.dumps(dict(coarse_sign_vectors=draws.tolist(),complexity=details,opportunity=info),indent=1))
    if not (out/"informed_observer.npz").exists():panels._save(out/"informed_observer.npz",oracle(src,r,h))
    settings=json.loads((src/"map_settings.json").read_text())["ordinary"]["kernel"]
    net=maps.NeuralMap("attention");net.load_state_dict(torch.load(src/"attention.pt",map_location="cpu",weights_only=True));net.eval()
    ext={"kernel":lambda c,q,pr:maps.ordinary("kernel",settings,c,q,pr,r["edges"]),"attention":net.probabilities}
    calc(out,phase,seed,r,src/"targets.npz",tuple(ext),ext,h)
    for name in ext:
        with np.load(out/(name+".npz")) as d:
            c=d["choice"][:,:,:,2];np.testing.assert_array_equal(c,np.broadcast_to(c[0],c.shape))
    print("verified independently drawn block-sign histories",phase,seed,flush=True)

