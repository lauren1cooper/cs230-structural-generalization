"""System identification using a learned link-landmark factor graph and repeated physical observations."""
from pathlib import Path
import hashlib
import sys

import numpy as np
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[3]
sys.path.insert(0, str(EXPERIMENTS / "reach3d_structure"))
from physics import _geometry as linkage_kinematics, hand

# Known sampling rate of the recorded command and motion histories.
DT = 0.020
D = 26
UPPER_TRIANGLE = np.triu_indices(3)
MIRROR = UPPER_TRIANGLE[0] != UPPER_TRIANGLE[1]


def landmarks(q, v):
    """Zero-torque geometric derivatives only. No physical dynamics are called."""
    _, elbow_j, lower_j, hand_j, elbow_b, lower_b = linkage_kinematics(q, v)
    jac = np.stack((elbow_j, elbow_j + .5*lower_j, hand_j), axis=-3)
    bias = np.stack((elbow_b, elbow_b + .5*lower_b, elbow_b + lower_b), axis=-2)
    return jac, bias


def regressors(states):
    if states.ndim==4:
        worlds,segments,frames,dim=states.shape
        design=regressors(states.reshape(worlds*segments,frames,dim))
        return design.reshape(worlds,segments*(frames-1),4,D)
    mid = .5*(states[:, 1:] + states[:, :-1])
    q, v = mid[..., :4], mid[..., 4:]
    acc = np.diff(states[..., 4:], axis=1)/DT
    J, bias = landmarks(q, v)
    cart_acc = (J @ acc[..., None, :, None]).squeeze(-1) + bias
    # Each force message is an unrestricted symmetric 3x3 tensor times observed acceleration.
    i, j = UPPER_TRIANGLE
    design = J[..., i, :].swapaxes(-1, -2) * cart_acc[..., None, j]
    design[..., MIRROR] += (J[..., j[MIRROR], :].swapaxes(-1, -2) * cart_acc[..., None, i[MIRROR]])
    design = design.swapaxes(-3,-2).reshape(*q.shape[:-1],4,18)
    return np.concatenate((design, np.eye(4)*acc[...,None,:], np.eye(4)*v[...,None,:]), axis=-1)


def grams(states, torques, scale=None):
    X = regressors(states)
    raw = X.reshape(len(X),-1,D)
    if scale is None:
        scale = np.maximum(np.sqrt((raw**2).mean(axis=(0,1))), 1.e-8)
    scaled = raw/scale
    y = torques.reshape(len(torques),-1)
    return (scaled.swapaxes(1,2) @ scaled, (scaled.swapaxes(1,2) @ y[...,None]).squeeze(-1),
            scale, np.sum(y*y, axis=1))


def linear_solve(A, y, ridge=1.e-9):
    """Relative trace ridge accommodates SI units and source sizes."""
    size = A.shape[-1]
    jitter = np.maximum(np.trace(A,axis1=-1,axis2=-2)/size,1.e-12)*ridge
    reg = A + jitter[...,None,None] * np.eye(size)
    return np.linalg.solve(reg,y[...,None]).squeeze(-1)


def infer(G,g,model):
    b,U = model["base"],model["basis"]
    small = (U.T @ G) @ U
    right = (g - (G @ b[...,None]).squeeze(-1)) @ U
    return linear_solve(small, right)


def fit_space(states,torques,rank,iters=40):
    G,g,scale,yy = grams(states,torques)
    n = len(states)
    b = linear_solve(G.sum(axis=0),g.sum(axis=0))
    resid = g - (G @ b[:,None]).squeeze(-1)
    fits = linear_solve(G,resid,1.e-4)
    _,_,V = np.linalg.svd(fits - fits.mean(0),full_matrices=False)
    U = V[:rank].T
    history = []
    for iteration in range(iters):
        z = infer(G,g,dict(base=b,basis=U))
        z = z - z.mean(0)
        _,sig,Vz = np.linalg.svd(z,full_matrices=False)
        z = (z @ Vz.T) * (np.sqrt(n)/np.maximum(sig,1.e-10))
        H = np.column_stack((np.ones(n),z))
        outer = (H[:,:,None]*H[:,None,:]).reshape(n,-1)
        normal = (outer.T @ G.reshape(n,-1)).reshape(rank+1,rank+1,D,D)
        normal = normal.swapaxes(1,2).reshape((rank+1)*D,(rank+1)*D)
        A = linear_solve(normal,(H.T @ g).reshape(-1),1.e-10).reshape(rank+1,D)
        b,U = A[0],A[1:].T
        beta = H @ A
        residual2 = (yy - 2*(beta*g).sum(1) + (beta * (G@beta[...,None]).squeeze(-1)).sum(1)).sum()
        history.append(float(np.sqrt(max(residual2,0)/torques.size)))
    m = dict(base=b,basis=U,scale=scale,loss=np.asarray(history))
    m["latent"] = infer(G,g,m)
    return m


def unpack(beta):
    i,j = UPPER_TRIANGLE
    W = np.empty((*beta.shape[:-1],3,3,3))
    W[...,i,j] = beta[...,:18].reshape(*beta.shape[:-1],3,6)
    W[...,j,i] = W[...,i,j]
    return W, beta[...,18:22], beta[...,22:]


def solve_acc(q,v,u,W,I,B,eig_floor):
    J, k = landmarks(q,v)
    JW = J.swapaxes(-1,-2) @ W
    M = (JW @ J).sum(axis=-3) + np.eye(4)*I[...,None,:]
    rhs = u - v*B - (JW @ k[..., None]).sum(axis=-3).squeeze(-1)
    # Use SPD clipping only if an actual nonpositive or nearly singular mode occurs.
    eigmin = np.linalg.eigvalsh(M)[...,0]
    unsafe = eigmin < eig_floor
    if np.any(unsafe):
        values, vec = np.linalg.eigh(M[unsafe])
        M[unsafe] = (vec*np.maximum(values,eig_floor)[...,None,:]) @ vec.swapaxes(-1,-2)
    return np.linalg.solve(M,rhs[...,None]).squeeze(-1), int(unsafe.sum())


def rollout(rest, bank, betas, alpha, floor):
    """Simulate the learned dynamics, with parameters broadcast per inferred world."""
    n,m = bank.shape[:2]
    q = np.broadcast_to(rest[:,None,:4],(n,m,4)).copy()
    v = np.broadcast_to(rest[:,None,4:],(n,m,4)).copy()
    W,I,B = unpack(betas[:,None,:])
    clamp=0
    for k in range(bank.shape[2]):
        u = bank[:,:,k]
        for _ in range(8):
            a,c = solve_acc(q,v,u,W,I,B,floor)
            # Explicit midpoint approximates continuous inverse dynamics; alpha is
            # estimated from source displacements/velocities in the recorded data.
            mid_v=v+.5*DT*a
            mid_q=q+.5*DT*v+.125*DT**2*a
            a,c2=solve_acc(mid_q,mid_v,u,W,I,B,floor)
            q=q+DT*v+alpha*DT**2*a
            v=v+DT*a
            clamp+=c+c2
            if not np.isfinite(q).all() or np.max(np.abs(v))>1e5:
                raise ArithmeticError("Unstable learned mechanical trajectory")
    return hand(np.concatenate((q,v),axis=-1)),clamp


class Mechanics:
    def __init__(self, probe, query, alpha, eig_floor, seed):
        self.probe,self.query,self.alpha,self.floor = probe,query,alpha,eig_floor
        z=probe["latent"]
        self.pmean=z.mean(0)
        self.psd=np.maximum(z.std(0),1.e-9)
        self.probes=(z-self.pmean)/self.psd
        self.qmean=query["latent"].mean(0)
        self.qcoef=np.linalg.lstsq(self.probes,query["latent"]-self.qmean,rcond=1.e-9)[0]
        self.shuffle=np.random.default_rng([seed,341901]).permutation(len(z))
        self.clamps=0

    def probe_latent(self,trace,commands):
        G,g,_,_=grams(trace,commands,self.probe["scale"])
        z=infer(G,g,self.probe)
        return (z-self.pmean)/self.psd

    def coefficients(self,latent):
        return (self.query["base"]+latent @ self.query["basis"].T)/self.query["scale"]

    def parameters(self,trace,probe,after,variant):
        n=len(trace)
        if variant=="mean" or (variant=="linear" and not after):
            return np.broadcast_to(self.coefficients(self.qmean),(n,1,D))
        p=self.probe_latent(trace,probe) if after else None
        if variant=="linear":
            return self.coefficients(self.qmean+p @ self.qcoef)[:,None,:]
        z=self.query["latent"]
        if variant=="shuffle":
            z=z[self.shuffle]
        distance=np.sum((p[:,None]-self.probes[None])**2,axis=-1) if p is not None else None
        if variant=="unconditional" or distance is None:
            ids=np.broadcast_to(np.arange(len(z)),(n,len(z)))
        else:
            ids=np.argsort(distance,axis=1,kind="stable")[:,:64]
        if variant=="local_mean":
            return self.coefficients(z[ids].mean(axis=1))[:,None,:]
        # One dimension of query PCA provides deterministic stratification.
        pc=np.linalg.svd(z-self.qmean,full_matrices=False)[2][0]
        ordered=np.take_along_axis(ids,np.argsort(z[ids]@pc,axis=1,kind="stable"),axis=1)
        sampled=(np.arange(16)+.5)*(ids.shape[1]/16)
        return self.coefficients(z[ordered[:,sampled.astype(int)]])

    def endpoints(self,rest,bank,trace,probe,after,variant):
        ps=self.parameters(trace,probe,after,variant)
        result=[]
        for beta in ps.swapaxes(0,1):
            endpoint,clamps=rollout(rest,bank,beta,self.alpha,self.floor)
            result.append(endpoint)
            self.clamps+=clamps
        return np.stack(result,axis=1)

    def save(self,path):
        arrays={f"{group}_{name}":arr for group,model in (("query",self.query),("probe",self.probe)) for name,arr in model.items()}
        np.savez_compressed(path,**arrays,alpha=self.alpha,floor=self.floor,shuffle=self.shuffle)

    @classmethod
    def restore(cls,path):
        with np.load(path,allow_pickle=False) as d:
            models=[{name:d[group+"_"+name] for name in ("base","basis","scale","loss","latent")} for group in ("probe","query")]
            out=cls(*models,float(d["alpha"]),float(d["floor"]),0)
            out.shuffle=d["shuffle"]
        return out


def fit(source,history,seed,query_rank=2,probe_rank=1):
    states=np.asarray(source[history+"_states"])
    query_torques=np.repeat(source["commands"],8,axis=1)
    pm=fit_space(source["trace"],source["probe"],probe_rank)
    qm=fit_space(states,query_torques,query_rank)
    dv=np.diff(states[...,4:],axis=1)
    dx=np.diff(states[...,:4],axis=1)/DT-states[:,:-1,4:]
    alpha=np.sum(dx*dv)/np.sum(dv*dv)
    # Fit-derived numerical mass scale at source resets.
    beta=qm["base"]/qm["scale"]
    W,I,_=unpack(beta)
    J,_=landmarks(states[::32,0,:4],states[::32,0,4:])
    M=(J.swapaxes(-1,-2)@W@J).sum(axis=-3)+np.diag(I)
    floor=max(1.e-12,1.e-5*np.median(np.trace(M,axis1=-1,axis2=-2)/4))
    return Mechanics(pm,qm,float(alpha),float(floor),seed)


def choose(endpoints,goal,radius=.010,offset=None):
    if offset is not None:
        endpoints=endpoints+np.asarray(offset)[:,None,None,:]
    distance=np.linalg.norm(endpoints-goal[:,None,None],axis=-1)
    count=(distance<=radius).sum(1)
    mean_distance=distance.mean(1)
    best=np.where(count==count.max(1,keepdims=True),mean_distance,np.inf).argmin(1)
    mean=np.linalg.norm(endpoints.mean(1)-goal[:,None],axis=-1).argmin(1)
    return mean,best


class Policy:
    """Reusable controller wrapper; hit objective uses the same ensemble as the forecasts."""
    def __init__(self,model,variant="local",utility="hit"):
        self.model,self.variant,self.utility=model,variant,utility

    def predict(self,rest,bank,trace,probe,after=True):
        return self.model.endpoints(rest,bank,trace,probe,after,self.variant).mean(1)

    def pick(self,rest,bank,trace,probe,goal,after=True,offset=None):
        ep=self.model.endpoints(rest,bank,trace,probe,after,self.variant)
        mean,hit=choose(ep,goal,offset=offset)
        return hit if self.utility=="hit" else mean

