"""Experimental sampler defines the hidden relationship; learned maps see only observed coordinates."""
import numpy as np
KS=(4,16,64)
def law(gen,kind):
    a=np.zeros((7,2))
    if kind=="simple":a[0,0]=1
    else:
        terms=np.arange(1,4) if kind=="smooth" else np.arange(3,7)
        a[terms]=gen.normal(size=(len(terms),2))/(terms[:,None]**1.25)
        # A linear component permits globally oriented as well as curved relationships.
        if kind=="smooth":a[0,0]=gen.normal(scale=.4)
    return a
def permutation(x,a):
    q=x[:,None]*np.pi*np.arange(7)[None,:]
    y=a[0,0]*x+np.sin(q[:,1:])@a[1:,0]+np.cos(q[:,1:])@a[1:,1]
    return np.argsort(np.argsort(y,kind="stable"),kind="stable")
def catalog(r):
    L=len(r["meta_levels"]);rows=np.empty((L,L,4),int)
    for i in range(L):
        for j in range(L):rows[i,j]=np.flatnonzero((r["meta_xi"]==i)&(r["meta_yi"]==j))
    return rows
def meta_examples(r,seed,count,k,valid,curriculum="diverse",usage=None,row_log=None,law_log=None):
    gen=np.random.default_rng([43721001,seed,k,int(valid)])
    L=len(r["meta_levels"]);Q=8;rows=catalog(r)
    contexts=[];queries=[];labels=[];prior=[]
    order=np.argsort(r["meta_p"],kind="stable");up=r["meta_p"][order];cl=r["meta_class"][order]
    def CDFprior(q):
        j=np.clip(np.searchsorted(up,q)-64,0,len(up)-128)
        return np.stack([(np.bincount(cl[i:i+128],minlength=16)+.5)/136 for i in j])
    fixed_gen=np.random.default_rng(43788107)
    fixed=[law(fixed_gen,"smooth") for _ in range(4)]
    aux=np.random.default_rng([43788108,seed,k,int(valid)])
    for episode in range(count):
        func=law(gen,"smooth")
        if curriculum=="signed":func=law(aux,"simple")
        elif curriculum=="four":func=fixed[episode%4]
        elif curriculum=="mixed" and episode%2:func=law(aux,"rough")
        perm=permutation(r["meta_levels"],func)
        reflected=gen.random()<.5
        if reflected:perm=L-1-perm
        if law_log is not None:law_log.append(-func.copy() if reflected else func.copy())
        draw=gen.permutation(L)
        # Different hidden horizontal levels inside a training episode force interpolation.
        cx=gen.choice(draw[:24],k,replace=True);qx=draw[24:]
        ids=np.r_[cx,qx]
        reliable=gen.random(len(ids))<.75
        random_y=gen.integers(L,size=len(ids))
        ys=random_y if curriculum=="independent" else np.where(reliable,perm[ids],random_y)
        rep=np.full(len(ids),3) if valid else gen.integers(0,3,size=len(ids))
        s=rows[ids,ys,rep]
        if usage is not None:np.add.at(usage,s,1)
        if row_log is not None:row_log.append(s.copy())
        contexts.append(np.column_stack((r["meta_p"][s[:k]],r["meta_r"][s[:k]])))
        q=r["meta_p"][s[k:]]
        queries.append(q);labels.append(r["meta_class"][s[k:]]);prior.append(CDFprior(q))
    return tuple(np.stack(x) for x in (contexts,queries,labels,prior))
def held(phase,seed,r):
    gen=np.random.default_rng([43722001,seed])
    functions=np.stack([law(gen,k) for k in ["simple"]+["smooth"]*4+["rough"]*4])
    hist=r["context_levels"];test=r["target_levels"]
    out_r=[];out_y=[];targets=[]
    for f,a in enumerate(functions):
        base=permutation(hist,a)
        pairs=np.stack([permutation(v,a) for v in test])
        for sign in (0,1):
            tm=pairs if sign==0 else 31-pairs
            hm=base if sign==0 else 31-base
            targets.append(tm)
            signed_r=[];signed_y=[]
            for rep in range(4):
                gi=np.random.default_rng([43723001,seed,f,rep])
                xi=r["context_xi"][rep]
                # Shared exception draw and source probes across sign and history.
                yy_rand=gi.integers(32,size=64)
                reliable=gi.random(64)<.75
                target_y=np.where(reliable,hm[xi],yy_rand)
                opposite_y=np.where(reliable,31-hm[xi],yy_rand)
                sizes_r=[];sizes_y=[]
                for k in KS:
                    rows=np.arange(k)
                    sh=gi.permutation(k)
                    ys=np.array([target_y[:k],target_y[:k][sh],yy_rand[:k],opposite_y[:k]])
                    np.testing.assert_array_equal(np.sort(ys[0]),np.sort(ys[1]))
                    rv=r["context_r"][rep][rows[None],ys]
                    sizes_r.append(np.pad(rv,((0,0),(0,64-k))))
                    sizes_y.append(np.pad(ys,((0,0),(0,64-k)),constant_values=-1))
                signed_r.append(sizes_r);signed_y.append(sizes_y)
            out_r.append(signed_r);out_y.append(signed_y)
    return dict(functions=functions,target_index=np.array(targets),context_r=np.array(out_r),context_y=np.array(out_y),
                role=np.array(["matching","permuted","independent","opposite"]),stage=np.array(KS))
