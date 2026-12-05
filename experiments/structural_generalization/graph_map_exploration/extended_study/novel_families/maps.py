"""Context-set and attention maps with source-only probabilistic calibration."""
import numpy as np
import torch
from torch import nn
from scipy.special import ndtr
import itertools

def harmonic(x):
    f=torch.stack((torch.ones_like(x),x,torch.sin(x),torch.cos(x),torch.sin(2*x),torch.cos(2*x),torch.sin(4*x),torch.cos(4*x)),dim=-1)
    return f
def mlp(d,h,o):
    return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,o))
class NeuralMap(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.token=mlp(16,48,48)
        self.query=mlp(8,48,32)
        if kind=="attention":
            self.attention=mlp(48+8+32,48,4)
            self.value=mlp(48,48,32)
        self.head=nn.Sequential(nn.Linear(48+32+1+(128 if kind=="attention" else 0),64),nn.SiLU(),
                                nn.Linear(64,48),nn.SiLU(),nn.Linear(48,16))
    def forward(self,c,q,prior):
        b,k,_=c.shape;n=q.shape[1]
        e=self.token(torch.cat((harmonic(c[...,0]),harmonic(c[...,1])),dim=-1))
        u=self.query(harmonic(q));global_context=e.mean(1)[:,None].expand(-1,n,-1)
        parts=[global_context,u,torch.full_like(q[...,None],float(np.log2(k)/6))]
        if self.kind=="attention":
            diff=c[:,None,:,0]-q[:,:,None]
            v=self.value(e)
            scores=self.attention(torch.cat((e[:,None].expand(-1,n,-1,-1),harmonic(diff),
                                             u[:,:,None].expand(-1,-1,k,-1)),dim=-1))
            w=scores.softmax(2)
            message=torch.einsum("bqkh,bke->bqhe",w,v).flatten(2)
            parts.append(message)
        return self.head(torch.cat(parts,dim=-1))+prior.clamp_min(1e-8).log()
    @torch.no_grad()
    def probabilities(self,c,q,prior):
        t=lambda x:torch.tensor(x,dtype=torch.float32)
        parts=[]
        for k in range(0,len(q),32):parts.append(self(t(c[k:k+32]),t(q[k:k+32]),t(prior[k:k+32])).softmax(-1).numpy())
        return np.concatenate(parts).astype(float)
def gaussian(edges,mu,sd):
    upper=ndtr((edges-mu[...,None])/np.maximum(sd[...,None],1e-6))
    return np.diff(upper,axis=-1,prepend=0.,append=1.)
def normalized(x):return x/x.sum(axis=-1,keepdims=True)
def ordinary(kind,params,c,q,prior,edges):
    if kind=="background":return prior
    x=c[:,None,:,0];y=c[:,None,:,1]
    dx=x-q[:,:,None]
    count=c.shape[1]
    if kind=="kernel":
        bw,prior_mass,sd=params
        beta=bw*(16/count)**.35
        w=np.exp(-.5*(dx/beta)**2)
        # Each earlier observed response contributes a soft histogram, preserving finite support uncertainty.
        g=gaussian(edges,c[...,1],np.full(c.shape[:2],sd))
        return normalized(np.einsum("bqk,bkd->bqd",w,g)+prior_mass*prior)
    bandwidth,spread,prior_mix=params
    if kind=="affine":w=np.ones_like(dx)
    else:w=np.exp(-.5*(dx/(bandwidth*(16/count)**.25))**2)
    w0=w.copy()
    for _ in range(3):
        # Slope fit in query-centered coordinates with a zero-slope ridge and weak zero-mean intercept prior.
        a=w.sum(-1)+.15;b=(w*dx).sum(-1);d=(w*dx**2).sum(-1)+.15
        r=(w*y).sum(-1);s=(w*y*dx).sum(-1);det=a*d-b*b
        mean=(r*d-b*s)/det;slope=(a*s-b*r)/det
        err=y-mean[:,:,None]-slope[:,:,None]*dx
        w=w0*np.minimum(1.,.75/np.maximum(abs(err),1e-6))
    data_sd=np.sqrt((w*err**2).sum(-1)/(w.sum(-1)+1e-8))
    width=np.sqrt(spread**2+.4*data_sd**2)
    return (1-prior_mix)*gaussian(edges,mean,width)+prior_mix*prior
def loss(p,y):
    return -np.log(np.take_along_axis(np.maximum(p,1e-10),y[...,None],axis=-1)).mean()
def choose_ordinary(valid,edges):
    chosen={};record={}
    options={"kernel":list(itertools.product((.15,.35,.7),(.5,2.,5.),(.15,.35))),
             "affine":list(itertools.product((1.,),(.15,.4),(.2,.4))),
             "local_linear":list(itertools.product((.25,.6,1.2),(.15,.4),(.2,.4)))}
    for kind,configs in options.items():
        vals=[]
        for params in configs:
            err=[]
            for c,q,y,prior in valid.values():err.append(loss(ordinary(kind,params,c,q,prior,edges),y))
            vals.append(float(np.mean(err)))
        j=int(np.argmin(vals));chosen[kind]=configs[j];record[kind]=dict(configs=configs,losses=vals,selected=j)
    return chosen,record
def fit_neural(train,valid,kind,seed,steps=1200,fixed=False,save_at=None,rotate_contexts=False):
    import copy
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    net=NeuralMap(kind);optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0003)
    gen=np.random.default_rng([43725001,seed])
    tensors={k:tuple(torch.as_tensor(x,dtype=torch.long if i==2 else torch.float32) for i,x in enumerate(v)) for k,v in train.items()}
    best=None;bestloss=np.inf;chosen=None;curve={}
    for step in range(1,steps+1):
        k=(4,16,64)[gen.integers(3)]
        c,q,y,pr=tensors[k];ix=gen.integers(len(c),size=24)
        context=c[ix]
        if rotate_contexts:context=context.roll(1,dims=0)
        logits=net(context,q[ix],pr[ix]);obj=nn.functional.cross_entropy(logits.flatten(0,1),y[ix].flatten())
        optim.zero_grad();obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);optim.step()
        if save_at and step in save_at:torch.save(net.state_dict(),save_at[step])
        if step in (150,300,600,900,1200,2400,3600):
            ev=[loss(net.probabilities(cx,qu,p),ty) for cx,qu,ty,p in valid.values()]
            score=float(np.mean(ev));curve[step]=ev
            if (fixed and step==steps) or (not fixed and score<bestloss):
                bestloss=score;best=copy.deepcopy(net.state_dict());chosen=step
    net.load_state_dict(best)
    return net,dict(source_validation=curve,selected_step=chosen,parameter_count=sum(p.numel() for p in net.parameters()))
