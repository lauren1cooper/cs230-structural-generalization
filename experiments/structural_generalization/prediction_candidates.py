"""Development comparisons for the two candidate fixes. Keep the original outputs."""
import json
import numpy as np
import torch
from prediction_diagnosis import (HERE, RELIABILITY, RUNS, HISTORIES, SEEDS, options,
    save_case, summarize, interval, evaluation, training, worlds)
from prediction_models import PostureCue, EndpointMap

def direct(data,p):
    model=EndpointMap().fit(*(data[k] for k in ("lower","probe","upper","query")))
    cue=model.cue.predict(p["trace"],p["probe"])
    commands=np.concatenate([p["standard_cmd"][:,None],options(p)],axis=1)
    stages=np.stack([model.forecast(p["rest"],commands,c) for c in (np.zeros_like(cue),cue)])
    return dict(standard=stages[:,:,0],candidates=stages[:,:,1:],cue=cue),model

def corrected(folder,history,data,p):
    commands=options(p);n=len(commands)
    calibrated=PostureCue().fit(data["lower"],data["probe"])
    cue=training.tensor(calibrated.predict(p["trace"],p["probe"]))
    output={}
    for method in ("supervised","grbal"):
        model=training.load_model(folder / f"{history}_map_{method}"/"step2400.pt")
        w=tuple(v.detach() for v in training.private_weights(model.graph,n))
        updated=evaluation.adapt(model,w,None,p["trace"],p["probe"],.01)
        std=[];choices=[]
        for params,c in ((w,None),(updated,cue)):
            std.append(evaluation.forecast(model,params,c,p["rest"],p["standard_cmd"][:,None])[:,0])
            choices.append(evaluation.forecast(model,params,c,p["rest"],commands))
        output[f"{history}_calibrated_{method}"]=dict(standard=np.stack(std),candidates=np.stack(choices),cue=cue.numpy())
    return output

def main():
    torch.set_num_threads(1)
    files=[]
    for seed in SEEDS:
        path=RUNS/"development"/f"baseline_{seed}.npz"
        with np.load(path) as f:
            p={k:f[k] for k in f.files if "__" not in k}
        folder=RELIABILITY/"runs"/f"r{seed}"
        records={}
        for h in HISTORIES:
            with np.load(folder/f"{h}_train.npz") as data:
                records[f"{h}_endpoint"],_=direct(data,p)
                records.update(corrected(folder,h,data,p))
        out=path.with_name(f"candidate_{seed}.npz")
        save_case(out,p,records);files.append(out)
    rows,_=summarize(files,["calibrated_supervised","calibrated_grbal","endpoint"])
    (HERE/"prediction_candidates.json").write_text(json.dumps(rows,indent=2))
    for model,measures in rows.items():
        print(model)
        for k in ("standard_benefit","miss_benefit","pool_benefit"):
            print(k,interval([x[k] for x in measures]))
        for k in ("family_benefits","standard_matching","standard_independent","axis_benefit"):
            print(k,np.mean([x[k] for x in measures],axis=0))

if __name__=="__main__": main()
