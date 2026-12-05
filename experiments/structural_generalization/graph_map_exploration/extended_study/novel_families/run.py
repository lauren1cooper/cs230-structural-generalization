"""Train on source episodes, freeze weights, then calculate actions for newly sampled relationship histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from data import ROOT,SEEDS,authorize,folder,np,panels,make
from representation import run as represent
from episodes import KS,meta_examples,held
import maps
import torch
METHODS=("background","kernel","affine","local_linear","set","attention")
def fit(r,out,seed,netnames=("set","attention")):
    configs=out/"map_settings.json"
    if configs.is_file() and all((out/(m+".pt")).is_file() for m in netnames):
        d=json.loads(configs.read_text());nets={}
        for m in netnames:
            net=maps.NeuralMap(m);net.load_state_dict(torch.load(out/(m+".pt"),map_location="cpu",weights_only=True));nets[m]=net
        return nets,d["ordinary"]
    train={k:meta_examples(r,seed,1536,k,False) for k in KS}
    valid={k:meta_examples(r,seed,192,k,True) for k in KS}
    ordinary,rec=maps.choose_ordinary(valid,r["edges"])
    nets={}
    for m in netnames:
        nets[m],rec[m]=maps.fit_neural(train,valid,m,seed)
        torch.save(nets[m].state_dict(),out/(m+".pt"))
    configs.write_text(json.dumps(dict(ordinary=ordinary,validation=rec),indent=1))
    return nets,ordinary

def score_batch(w,which,h,r,target):
    # Decisions use only forecasts and task goal. Physical outcome access begins after selection.
    sample=r["predicted"].reshape(128,16,32,3)
    goal=np.repeat(target["goal"],32,axis=0)
    distance=1000*np.linalg.norm(sample-goal[:,None,None],axis=-1)
    probability=np.einsum("bqi,qia->bqa",w,distance<=10)
    av_distance=np.einsum("bqi,qia->bqa",w,distance)
    eligible=probability>=probability.max(-1,keepdims=True)-1e-12
    ch=np.where(eligible,av_distance,np.inf).argmin(-1)
    pred=np.einsum("bqi,qiac->bqac",w,sample)
    close=np.linalg.norm(pred-goal[None,:,None],axis=-1).argmin(-1)
    qidx=np.arange(128);yidx=np.arange(32)
    truth=target["truth"].reshape(128,32,32,3)
    ds=1000*np.linalg.norm(truth-goal[:,None,None],axis=-1)
    hit=(ds<=10).astype(float)
    law=h["target_index"][which].reshape(-1,128)
    lm=ds[qidx[None],law,ch]
    potential=ds[qidx[None,:,None],yidx[None,None],ch[:,:,None]]
    lh=hit[qidx[None],law]
    fr=hit.mean(1)
    tr=truth[qidx[None],law]
    l_sq=1e6*np.square(pred-tr).sum(-1).mean(-1)
    var=np.square(truth-truth.mean(1,keepdims=True)).sum(-1).mean((1,2))
    random_sq=1e6*(np.square(pred-truth.mean(1)[None]).sum(-1).mean(-1)+var[None,:])
    return dict(weights=w.copy(),choice=ch.astype(np.int16),closest=close.astype(np.int16),
       lawful_miss=lm,independent_miss=potential.mean(-1),lawful_hit=lm<=10,independent_hit=(potential<=10).mean(-1),
       lawful_forecast_mse=l_sq,independent_forecast_mse=random_sq,
       lawful_brier=((probability-lh)**2).mean(-1),independent_brier=(probability**2-2*probability*fr+fr).mean(-1),
       lawful_available=(ds[qidx[None],law].min(-1)<=10),independent_available=np.broadcast_to((ds.min(-1)<=10).mean(-1),ch.shape))
def calc(out,phase,seed,representation=None,target_file=None,methods=METHODS,external=None,history_record=None):
    torch.set_num_threads(1)
    r=panels._read(out/"representation.npz") if representation is None else representation
    nets,configs=({}, {}) if external else fit(r,out,seed,tuple(m for m in ("set","attention") if m in methods))
    h=held(phase,seed,r) if history_record is None else history_record
    if not (out/"histories.npz").exists():panels._save(out/"histories.npz",h)
    target=panels._read(target_file or out/"targets.npz")
    for m in methods:
        dst=out/(("background_policy" if m=="background" else m)+".npz")
        if dst.is_file():continue
        collected={}
        for ki,k in enumerate(KS):
            # Training identifiers, permutation coefficients, true vertical values never reach the model.
            obs=h["context_r"][:,:,ki,:,:k] # orientation, history draw, role, K
            px=np.broadcast_to(r["context_p"][None,:,None,:k],obs.shape)
            c=np.stack((px,obs),axis=-1).reshape(-1,k,2)
            orientations=len(h["target_index"])
            which=np.repeat(np.arange(orientations),4*4)
            blocks={}
            for j in range(0,len(c),12):
                cx=c[j:j+12];q=np.broadcast_to(r["target_p"].reshape(1,128),(len(cx),128))
                prior=np.broadcast_to(r["prior"].reshape(1,128,16),(len(cx),128,16))
                if external:w=external[m](cx,q,prior)
                elif m in nets:w=nets[m].probabilities(cx,q,prior)
                else:w=maps.ordinary(m,configs.get(m),cx,q,prior,r["edges"])
                w=np.maximum(w,0);w/=w.sum(-1,keepdims=True)
                outrow=score_batch(w,which[j:j+len(cx)],h,r,target)
                for field,v in outrow.items():blocks.setdefault(field,[]).append(v)
            for field,v in blocks.items():
                arr=np.concatenate(v)
                collected.setdefault(field,[]).append(arr.reshape(orientations,4,4,4,32,*arr.shape[2:]))
        panels._save(dst,{key:np.stack(v,axis=2) for key,v in collected.items()})
        print("novel scored",phase,seed,m,flush=True)
def worker(job):
    phase,seed,inputs=job;authorize(phase,seed)
    out=folder(phase,seed)
    if inputs=="make":make((phase,seed))
    else:
        while not (out/"targets.npz").is_file():time.sleep(10)
    represent((phase,seed));calc(out,phase,seed)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=SEEDS);a.add_argument("--workers",type=int,default=1)
    a.add_argument("--inputs",choices=("make","wait"),default="make");a.add_argument("--seed",nargs="+",type=int)
    p=a.parse_args()
    with ProcessPoolExecutor(p.workers) as ex:list(ex.map(worker,[(p.phase,s,p.inputs) for s in p.seed or SEEDS[p.phase]]))
