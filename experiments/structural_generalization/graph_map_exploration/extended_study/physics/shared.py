"""Fixed mechanical decoder, probe GNN, and swappable history-conditioned distributions."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import ndtri
from scipy.stats import qmc
from mechanics import Mechanics, fit_space, grams, infer, landmarks, unpack, rollout, regressors, D, DT


def rank_validation(states,actions):
    held=np.arange(len(states))%5==0
    k=actions.shape[1]//2
    scores={}
    for r in (1,2,4):
        m=fit_space(states[~held],actions[~held],r)
        G,g,_,_=grams(states[held,:k+1],actions[held,:k],m["scale"])
        z=infer(G,g,m)
        beta=(m["base"]+z @ m["basis"].T)/m["scale"]
        X=regressors(states[held,k:])
        residual=(X @ beta[:,None,:,None]).squeeze(-1)-actions[held,k:]
        err=np.mean(residual**2,axis=(1,2))
        scores[r]=(float(err.mean()),float(err.std(ddof=1)/np.sqrt(len(err))))
    best=min(scores,key=lambda r:scores[r][0])
    thresh=scores[best][0]+max(scores[best][1],scores[best][0]*.01)
    return min(r for r in scores if scores[r][0]<=thresh),scores


def local_evidence(states,actions,pm):
    X=regressors(states)/pm["scale"]
    slopes = X @ pm["basis"]
    residual=actions-X@pm["base"]
    # For each joint, form information and residual score summed across observed time samples.
    S=slopes.transpose(0,2,1,3)
    a=S.swapaxes(-1,-2)@S
    rhs=(S.swapaxes(-1,-2)@residual.transpose(0,2,1)[...,None]).squeeze(-1)
    rank=a.shape[-1]
    eps=np.maximum(np.trace(a,axis1=-1,axis2=-2)/rank,1.e-10)*1.e-4
    z=np.linalg.solve(a+eps[...,None,None]*np.eye(rank),rhs[...,None]).squeeze(-1)
    return z,np.log(np.maximum(np.diagonal(a,axis1=-1,axis2=-2),1.e-12))


def node_features(trace,probe):
    q=trace[:,0,:4]; v=trace[:,0,4:]
    dq=(trace[:,1:,:4]-q[:,None]).transpose(0,2,1)
    rates=trace[:,1:,4:].transpose(0,2,1)
    motor=probe.transpose(0,2,1)
    J,_=landmarks(q,v)
    return np.concatenate((q[...,None],np.sin(q)[...,None],np.cos(q)[...,None],v[...,None],
                           dq,rates,motor,J[:,-1].swapaxes(-1,-2)),axis=-1)


def tensor(x):
    return torch.tensor(np.asarray(x),dtype=torch.float32)


class ProbeGraph(nn.Module):
    def __init__(self,dim,rank,method):
        super().__init__()
        self.method=method
        self.encode=nn.Linear(dim+4,32)
        self.message=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,32))
        self.attention=nn.Linear(32,1)
        self.out=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,rank))
        self.register_buffer("identity",torch.eye(4))
        if method=="force_gnn":
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)
            nn.init.zeros_(self.attention.weight)
            nn.init.zeros_(self.attention.bias)

    def forward(self,features,local_z):
        B=len(features)
        h=torch.nn.functional.silu(self.encode(torch.cat((features,self.identity.expand(B,-1,-1)),dim=-1)))
        for _ in range(3):
            zero=torch.zeros_like(h[:,:1])
            left=torch.cat((zero,h[:,:-1]),1)
            right=torch.cat((h[:,1:],zero),1)
            h=h+torch.nn.functional.silu(self.message(torch.cat((left,h,right),dim=-1)))
        result=self.out(h.mean(dim=1))
        if self.method=="force_gnn":
            result=result+(self.attention(h).softmax(1)*local_z).sum(1)
        return result


class Encoder:
    def __init__(self,method,pm):
        self.method,self.pm=method,pm
        self.mean=pm["latent"].mean(0)
        self.sd=np.maximum(pm["latent"].std(0),1.e-8)
        self.net=None

    def inputs(self,trace,cmd):
        raw=node_features(trace,cmd)
        if self.method=="raw_gnn":
            return raw,np.zeros((*raw.shape[:2],len(self.mean)))
        loc,info=local_evidence(trace,cmd,self.pm)
        scaled=np.clip((loc-self.mean)/self.sd,-5,5)
        return np.concatenate((raw,scaled,info),axis=-1),scaled

    def fit(self,trace,cmd,seed):
        x,z=self.inputs(trace,cmd)
        self.xm=x.mean(axis=(0,1)); self.xs=np.maximum(x.std(axis=(0,1)),1.e-6)
        self.net=ProbeGraph(x.shape[-1],len(self.mean),self.method)
        xx=tensor((x-self.xm)/self.xs); zz=tensor(z)
        yy=tensor((self.pm["latent"]-self.mean)/self.sd)
        rng=np.random.default_rng([seed,17868])
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.0001)
        self.loss=[]
        for _ in range(512):
            ids=rng.integers(len(x),size=64)
            pred=self.net(xx[ids],zz[ids])
            loss=(pred-yy[ids]).square().mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
            self.loss.append(float(loss.detach()))
        return self

    def predict(self,trace,cmd):
        if self.method=="analytic":
            G,g,_,_=grams(trace,cmd,self.pm["scale"])
            return (infer(G,g,self.pm)-self.mean)/self.sd
        x,z=self.inputs(trace,cmd)
        if self.method=="uniform":
            return z.mean(axis=1)
        with torch.no_grad():
            return self.net(tensor((x-self.xm)/self.xs),tensor(z)).numpy().astype(float)


class DensityHead(nn.Module):
    def __init__(self,dim,rank):
        super().__init__()
        self.rank=rank
        self.net=nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),
                               nn.Linear(32,4*(1+rank*2)))

    def forward(self,z):
        output=self.net(z).reshape(len(z),4,1+2*self.rank)
        means=output[:,:,1:1+self.rank]
        std=.025+torch.nn.functional.softplus(output[:,:,1+self.rank:])
        return output[:,:,0].log_softmax(1),means,std

    def fit(self,contexts,targets,seed):
        self.center=targets.mean(0);self.sd=np.maximum(targets.std(0),1.e-8)
        x=tensor(contexts);y=tensor((targets-self.center)/self.sd)
        rng=np.random.default_rng([seed,17869])
        optimizer=torch.optim.AdamW(self.parameters(),lr=.002,weight_decay=.0001)
        self.loss=[]
        for _ in range(512):
            ids=rng.integers(len(x),size=64)
            logp,m,s=self(x[ids])
            density=-.5*((y[ids,None]-m)/s).square().sum(-1)-s.log().sum(-1)
            loss=-torch.logsumexp(logp+density,dim=1).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
            self.loss.append(float(loss.detach()))
        return self

    @torch.no_grad()
    def samples(self,contexts):
        logp,mu,std=self(tensor(contexts))
        prob=logp.exp().numpy()
        means,scales=mu.numpy(),std.numpy()
        unit=qmc.Sobol(self.rank+1,scramble=True,seed=17870).random_base2(4)
        labels=(unit[None,:,0,None]>prob.cumsum(axis=-1)[:,None,:]).sum(-1).clip(0,3)
        rows=np.arange(len(prob))[:,None]
        return self.center+self.sd*(means[rows,labels]+scales[rows,labels]*ndtri(unit[None,:,1:]))


class SharedDynamics:
    def __init__(self,pm,qm,alpha,floor,seed):
        self.background=Mechanics(pm,qm,alpha,floor,seed)
        self.encoders={}
        self.rank_test={}


def fit_shared_background(source,seed,probe_rank=1,query_rank=2,encoders=("analytic","raw_gnn","force_gnn","uniform"),select_rank=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    states=source["mixed_states"];cmd=np.repeat(source["commands"],8,axis=1)
    trace=source["trace"];probe=source["probe"]
    rank_log={}
    if select_rank:
        probe_rank,rank_log["probe"]=rank_validation(trace,probe)
        query_rank,rank_log["query"]=rank_validation(states,cmd)
    pm=fit_space(trace,probe,probe_rank);qm=fit_space(states,cmd,query_rank)
    segments=states.reshape(-1,states.shape[-2],states.shape[-1])
    dv=np.diff(segments[...,4:],axis=1)
    dx=np.diff(segments[...,:4],axis=1)/DT-segments[:,:-1,4:]
    alpha=float(np.sum(dx*dv)/np.sum(dv*dv))
    starts=states.reshape(len(states),-1,8)[::32,0]
    W,I,_=unpack(qm["base"]/qm["scale"]);J,_=landmarks(starts[:,:4],starts[:,4:])
    M=(J.swapaxes(-1,-2)@W@J).sum(axis=-3)+np.diag(I)
    floor=max(1.e-12,1.e-5*np.median(np.trace(M,axis1=-1,axis2=-2)/4))
    model=SharedDynamics(pm,qm,alpha,floor,seed)
    model.rank_test=rank_log
    for name in encoders:
        enc=Encoder(name,pm)
        if name.endswith("gnn"):
            torch.manual_seed(seed)
            enc.fit(trace,probe,seed)
        model.encoders[name]=enc
    return model


class HistoryMap:
    def __init__(self,common,source,history,seed,encoders=None,fit_density=True):
        self.common=common
        q=common.background.query
        act=np.repeat(source["commands"],8,axis=1)
        G,g,_,_=grams(source[history+"_states"],act,q["scale"])
        self.targets=infer(G,g,q)
        self.shuffle=np.random.default_rng([seed,17873]).permutation(len(self.targets))
        self.encodings={}
        self.heads={}
        for name in encoders or common.encoders:
            enc=common.encoders[name]
            self.encodings[name]=enc.predict(source["trace"],source["probe"])
            if fit_density and name=="force_gnn":
                torch.manual_seed(seed)
                head=DensityHead(self.encodings[name].shape[1],self.targets.shape[1])
                self.heads[name]=head.fit(self.encodings[name],self.targets,seed)

    def local_samples(self,contexts,training,z):
        dist=np.sum((contexts[:,None]-training[None])**2,axis=-1)
        ids=np.argsort(dist,axis=1,kind="stable")[:,:64]
        pc=np.linalg.svd(z-z.mean(0),full_matrices=False)[2][0]
        ordered=np.take_along_axis(ids,np.argsort(z[ids]@pc,axis=1,kind="stable"),axis=1)
        return z[ordered[:,np.arange(2,64,4)]]

    def parameters(self,trace,probe,after,method):
        base=self.common.background
        if not after or method=="unconditional":
            return base.parameters(trace,probe,False,"unconditional")
        if method=="mean":
            return np.broadcast_to(base.coefficients(self.targets.mean(0)),(len(trace),1,D))
        name=method.removeprefix("shuffle_").removesuffix("_density")
        enc=self.common.encoders[name]
        test=enc.predict(trace,probe)
        if method.endswith("_density"):
            return base.coefficients(self.heads[name].samples(test))
        z=self.targets[self.shuffle] if method.startswith("shuffle_") else self.targets
        return base.coefficients(self.local_samples(test,self.encodings[name],z))

    def endpoints(self,rest,bank,trace,probe,after=True,method="force_gnn"):
        ps=self.parameters(trace,probe,after,method)
        model=self.common.background
        result=[];counts=0
        for beta in ps.swapaxes(0,1):
            ep,clamps=rollout(rest,bank,beta,model.alpha,model.floor)
            result.append(ep);counts+=clamps
        self.last_clamps=counts
        return np.stack(result,axis=1)


def _pack_encoder(enc):
    payload={"method":enc.method}
    if enc.net is not None:
        payload.update(xm=torch.from_numpy(enc.xm),xs=torch.from_numpy(enc.xs),
                       net=enc.net.state_dict(),loss=enc.loss)
    return payload


def save_history_map(path,m):
    """Weights-only archive of the common system, estimated responses, maps, and training losses."""
    bg=m.common.background
    payload={"probe":{k:torch.as_tensor(v) for k,v in bg.probe.items()},
             "query":{k:torch.as_tensor(v) for k,v in bg.query.items()},
             "alpha":float(bg.alpha),"floor":float(bg.floor),
             "encoders":{k:_pack_encoder(v) for k,v in m.common.encoders.items()},
             "rank_test":m.common.rank_test,"targets":torch.as_tensor(m.targets),
             "shuffle":torch.as_tensor(m.shuffle),"encodings":{k:torch.as_tensor(v) for k,v in m.encodings.items()},
             "heads":{k:dict(net=v.state_dict(),center=torch.as_tensor(v.center),sd=torch.as_tensor(v.sd),
                             loss=v.loss) for k,v in m.heads.items()}}
    torch.save(payload,path)


def restore_history_map(path):
    p=torch.load(path,map_location="cpu",weights_only=True)
    pm,qm=({k:v.numpy() for k,v in p[name].items()} for name in ("probe","query"))
    common=SharedDynamics(pm,qm,p["alpha"],p["floor"],0)
    common.rank_test=p["rank_test"]
    for name,v in p["encoders"].items():
        enc=Encoder(name,pm)
        if "net" in v:
            enc.xm,enc.xs=v["xm"].numpy(),v["xs"].numpy()
            enc.net=ProbeGraph(len(enc.xm),len(enc.mean),name)
            enc.net.load_state_dict(v["net"]);enc.loss=v["loss"]
        common.encoders[name]=enc
    m=HistoryMap.__new__(HistoryMap)
    m.common=common
    m.targets=p["targets"].numpy();m.shuffle=p["shuffle"].numpy()
    m.encodings={k:v.numpy() for k,v in p["encodings"].items()}
    m.heads={}
    for name,v in p["heads"].items():
        head=DensityHead(m.encodings[name].shape[1],m.targets.shape[1])
        head.load_state_dict(v["net"]);head.loss=v["loss"]
        head.center,head.sd=v["center"].numpy(),v["sd"].numpy()
        m.heads[name]=head
    return m
