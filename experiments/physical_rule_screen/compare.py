"""New matched and shuffled fits on the tasks selected by the simulator-only screen."""
import os
for flag in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[flag]="1"
import argparse,itertools,json,sys,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from worlds import *
from evaluate import forecast,choose
sys.path.insert(0,str(ROOT.parent/"brake_target_learning"))
import learn
import torch
from models import load_predictor
from panel import pool_at
REPS=(101,202,303,404,505)
SOURCES=(*RULES,"shuffled")
def packed(path,**arrays):
    tmp=path.with_suffix(".part.npz");np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
def coefficients(rng):
    positive=(np.arange(16)+rng.uniform(.05,.95,16))/16
    xs=np.r_[positive,-positive]
    for _ in range(1000):
        shuffled=rng.permutation(xs)
        if abs(np.corrcoef(xs,shuffled)[0,1])<.08:break
    else:raise ValueError("Could not balance the shuffled control")
    return xs,shuffled
def recording(worlds,initial,cmd):
    path=moves(worlds,initial,cmd)
    return observe(np.concatenate([initial[:,None],path],axis=1))
def dataset(kind,rep,source,valid):
    rng=np.random.default_rng([8122231 if valid else 7133471,rep])
    xs,shuffled=coefficients(rng)
    ys=xs if source=="direct" else -xs if source=="reverse" else shuffled
    count=64 if valid else 1024
    ids=rng.permutation(np.tile(np.arange(32),count//32))
    data={k:[] for k in ("lower","upper","probe","query")}
    for start in range(0,count,16):
        idx=ids[start:start+16]
        init,rest,goal=map(np.stack,zip(*(starts(rng,bool((start+i)%2)) for i in range(len(idx)))))
        worlds=[World(kind,xs[w],ys[w],s[4:6]) for w,s in zip(idx,init)]
        probe=right(init[:,1:4])
        lower=recording(worlds,init,probe)
        # Mix initial and later movement states with a rule-blind data collection policy.
        state=rest.copy()
        preparatory_steps=int(rng.choice([0,0,1,2,4,6,8]))
        for _ in range(preparatory_steps):
            angle=rng.uniform(-.85,.85,(len(idx),1));amp=rng.uniform(.1,.85,(len(idx),1))
            motor=options(state,goal,angle,amp)[:,0];state=moves(worlds,state,motor)[:,-1]
        angle=rng.uniform(-np.deg2rad(65),np.deg2rad(65),(len(idx),1));amp=rng.random((len(idx),1))
        amp[rng.random(len(idx))<1/N]=0
        cmd=options(state,goal,angle,amp)[:,0]
        upper=recording(worlds,state,cmd)
        for k,v in zip(data,(lower,upper,np.repeat(probe[:,None],8,axis=1),np.repeat(cmd[:,None],8,axis=1))):
            data[k].append(v)
    return dict(**{k:np.concatenate(v) for k,v in data.items()},xs=xs,ys=ys,world=ids)
def make_test(kind,rep):
    cases=[]
    for b in range(12):
        rng=np.random.default_rng([9141793,rep,b])
        init,rest,goal=starts(rng,bool(b%2));angles,amps=innovations(rng)
        for i,x in enumerate(levels(rng)):
            for f,rule in enumerate(RULES):
                y=second(x,rule);w=World(kind,x,y,init[4:6]);motor=right(init[None,1:4])
                trace=recording([w],init[None],motor)[0]
                opts=options(rest[None],goal,angles[0],amps[0])[0]
                truth=tip(w.move(rest,opts)[:,-1,1:4])
                cases.append(dict(init=init,rest=rest,goal=goal,angles=angles,amps=amps,trace=trace,
                    probe=np.repeat(motor,8,axis=0),truth=truth,x=x,y=y,rule=f,block=b))
    return {k:np.stack([r[k] for r in cases]) for k in cases[0]}
def data_job(spec):
    kind,rep,source=spec;base=ROOT/"runs"/kind/f"r{rep}";base.mkdir(parents=True,exist_ok=True)
    if source=="test":
        p=base/"test.npz"
        if not p.exists():packed(p,**make_test(kind,rep))
    else:
        for valid in (False,True):
            p=base/(source+("_val" if valid else "")+".npz")
            if not p.exists():packed(p,**dataset(kind,rep,source,valid))
def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def evaluate(predictor,kind,p):
    n=len(p["x"]);shape=(2,n,DECISIONS)
    states=np.empty((*shape[:2],DECISIONS+1,11));choices=np.empty(shape,np.int16);commands=np.empty((*shape,3))
    predictions=np.empty((*shape,N,2),np.float32)
    for c in range(2):
        for i in range(0,n,8):
            ix=slice(i,i+8);ii=np.arange(8)
            lower=p["trace"][ix];probe=p["probe"][ix]
            mem=predictor.adapt(lower if c else lower[:,:1],probe if c else probe[:,:0])
            goals=p["goal"][ix]
            worlds=[World(kind,p["x"][j],p["y"][j],p["init"][j,4:6]) for j in range(i,i+8)]
            state=p["rest"][ix].copy();states[c,ix,0]=state
            for k in range(DECISIONS):
                opts=options(state,goals,p["angles"][ix,k],p["amps"][ix,k])
                pred=forecast(mem,observe(state),opts)
                pick=choose(pred,goals);motor=opts[ii,pick]
                state=moves(worlds,state,motor)[:,-1]
                choices[c,ix,k]=pick;states[c,ix,k+1]=state
                commands[c,ix,k]=motor;predictions[c,ix,k]=pred
    return dict(states=states,choices=choices,commands=commands,predictions=predictions)
def fit_job(spec):
    torch.set_num_threads(1)
    kind,rep,source,method=spec;base=ROOT/"runs"/kind/f"r{rep}";folder=base/f"{source}_{method}"
    folder.mkdir(parents=True,exist_ok=True);ck=folder/"selected.pt"
    if not ck.exists():
        keys=("lower","upper","probe","query")
        with np.load(base/(source+".npz")) as training, np.load(base/(source+"_val.npz")) as validation:
            learn.train(folder,{k:training[k] for k in keys},{k:validation[k] for k in keys},rep,"graph",method)
    result=folder/"outcomes.npz"
    if not result.exists():
        with torch.no_grad():results=evaluate(load_predictor(ck),kind,read(base/"test.npz"))
        packed(result,**results,checkpoint=sha(ck),test_panel=sha(base/"test.npz"))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("data","fit"));parser.add_argument("--workers",type=int,default=8);args=parser.parse_args()
    selected=json.loads((ROOT/"screen.json").read_text())["selected"]
    jobs=list(itertools.product(selected,REPS,(*SOURCES,"test"))) if args.stage=="data" else list(itertools.product(selected,REPS,SOURCES,("supervised","grbal")))
    with ProcessPoolExecutor(args.workers) as pool:
        tasks=[pool.submit(data_job if args.stage=="data" else fit_job,spec) for spec in jobs]
        for i,task in enumerate(as_completed(tasks),1):
            task.result()
            if i==1 or i%5==0 or i==len(tasks):print(args.stage,i,"/",len(tasks),flush=True)

