"""Cross the attention map's source curricula with identical new-family histories."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from data import ROOT,SEEDS,authorize,folder,np,panels
from episodes import KS,meta_examples
from novel_families.run import calc
import maps
import torch

COURSES=("independent","signed","four","diverse","mixed")
def run(job):
    phase,seed=job;authorize(phase,seed)
    src=folder(phase,seed);out=ROOT/"diversity_runs"/phase/f"r{seed}"
    out.mkdir(parents=True,exist_ok=True)
    while not (src/"representation.npz").is_file():time.sleep(10)
    r=panels._read(src/"representation.npz")
    valid={k:meta_examples(r,seed,192,k,True) for k in KS}
    for course in COURSES:
        names=[course]+(["diverse_long"] if course=="diverse" else [])
        if all((out/(name+".npz")).is_file() for name in names):continue
        settings=out/(course+"_training.json")
        if not settings.is_file() or not all((out/(name+".pt")).exists() for name in names):
            usage=np.zeros(len(r["meta_p"]),int)
            train={k:meta_examples(r,seed,1536,k,False,course,usage) for k in KS}
            marks={1200:out/(course+".pt")}
            if course=="diverse":marks[3600]=out/"diverse_long.pt"
            _,record=maps.fit_neural(train,valid,"attention",seed,steps=max(marks),fixed=True,save_at=marks)
            record["episode_bank_source_count"]=int(np.count_nonzero(usage))
            record["effective_source_count"]=float(usage.sum()**2/(usage@usage))
            record["source_use"]=usage.tolist()
            settings.write_text(json.dumps(record))
        for name in names:
            net=maps.NeuralMap("attention")
            net.load_state_dict(torch.load(out/(name+".pt"),weights_only=True,map_location="cpu"));net.eval()
            calc(out,phase,seed,r,src/"targets.npz",(name,),{name:net.probabilities})
        print("completed history curriculum",phase,seed,course,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("phase",choices=("development","final"))
    a.add_argument("--workers",type=int,default=1);a.add_argument("--seed",type=int,nargs="+")
    p=a.parse_args();ids=list(SEEDS[p.phase])[:8]
    with ProcessPoolExecutor(p.workers) as ex:list(ex.map(run,[(p.phase,s) for s in p.seed or ids]))

