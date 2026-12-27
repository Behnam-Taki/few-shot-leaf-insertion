"""Dev only. Conditional vMF inference, one joint old/new host, and counterfactual decisions."""
import numpy as np
from scipy.special import logsumexp
from scipy.special import softmax
from sphere import moments,logZ,h
from model4 import Layout, Context, GRID, f1s, parent
from itertools import product

def norm(x):
    return np.linalg.norm(x,axis=-1)

def units(x):
    x=np.asarray(x,dtype=np.float64)
    n=norm(x)
    if not np.isfinite(n).all() or np.min(n)<1e-12:
        raise ValueError("A centered observation or mean direction is zero or nonfinite")
    return x/n[...,None]

def estimate(e,L):
    groups={}
    for j,name in enumerate(e.old):
        g=parent(name)
        X=units(e.Xtr[e.ytr==j])
        if len(X)<2: raise ValueError('Need at least two documents per old class')
        groups.setdefault(g,[]).append(X)
    W,B,k,t=moments(list(groups.values()),e.Xtr.shape[1])
    if not k>0: raise ValueError('No identifiable positive concentration from the training pool')
    P=units(np.stack([np.mean([x.mean(0) for x in groups[u]],0) for u in L.u]))
    return dict(W=float(W),B=float(B),kappa=float(k),tau=float(t),alpha=float(t/k),
                donors=sum(len(v)>1 for v in groups.values())),P[L.assign]

def pp(U,X,k):
    """Exact posterior predictive with a shared positive affine host conversion.
    X has unit rows. U contains posterior natural parameters, one per class.
    The omitted -logZ(k) cancels exactly against the same reference term.
    """
    d=X.shape[1]
    lengths=norm(U)
    med=float(np.median(lengths))
    if med<=1e-12: raise ValueError("Undefined predictive scale at zero median length")
    r0=np.hypot(med,k)
    offset=float(logZ(r0,d)-logZ(med,d))
    slope=float(k*med*h(r0,d))
    if not np.isfinite(slope) or slope<=0: raise ValueError("Non-positive predictive slope")
    r=np.sqrt(np.maximum(lengths[None,:]**2+k*k+2*k*(X@U.T),0.))
    out=(logZ(r,d)-logZ(lengths,d)-offset)/slope
    if not np.isfinite(out).all(): raise FloatingPointError("Invalid predictive scores")
    return out

def terminals(X,S,P,prior):
    # S is [new leaves, shots, d], with no access to query labels.
    X=np.asarray(X,dtype=float)
    Z=units(X); qnorm=norm(X)[:,None]
    k,t=prior['kappa'],prior['tau']
    raw=k*units(S).sum(1)
    post=raw+t*P
    return {'OFF': X@units(raw).T,'MAP':X@units(post).T,
            'PP':qnorm*pp(post,Z,k),'PP0':qnorm*pp(raw,Z,k)}

def maxima(z,sets):
    # Each index set is ascending. Ties always go to the smallest leaf id.
    idx=np.empty((len(z),len(sets)),np.int32)
    mx=np.empty(idx.shape,float)
    sums=np.empty(idx.shape,float)
    rr=np.arange(len(z))
    for j,f in enumerate(sets):
        v=z[:,f]
        ii=v.argmax(1)
        idx[:,j]=f[ii]
        mx[:,j]=v[rr,ii]
        sums[:,j]=mx[:,j]+np.log(np.exp(v-mx[:,j,None]).sum(1))
    return mx,idx,sums

class Selector:
    """Same argmax as Context.scores. Reuse parent log-sums across offsets."""
    def __init__(self,ctx):
        self.ctx=ctx
        self.L=L=ctx.L
        self.rows=np.arange(len(ctx.x))
        self.oi=ctx.old.argmax(1)
        self.om=ctx.old[self.rows,self.oi]
        if ctx.kind=='local':
            self.am,self.ai,_=maxima(ctx.old,L.o)
            left=np.setdiff1d(np.arange(L.n),np.concatenate(L.o))
            if len(left):
                self.ri=left[ctx.old[:,left].argmax(1)]
                self.rm=ctx.old[self.rows,self.ri]
            else: self.ri=None

    def prepare(self,x):
        d=self.ctx
        raw=d.prefix+x
        if d.kind=='global':
            ix=raw.argmax(1)
            return raw[self.rows,ix],self.L.n+ix
        nm,ni,nz=maxima(raw,self.L.j)
        return nm,ni+self.L.n,nz-d.reach

    def predict(self,cache,bias):
        if self.ctx.kind=='global':
            z,idx=cache
            return np.where(self.om>=z+bias,self.oi,idx)
        nm,ni,nz=cache
        flag=self.am>=nm+bias
        who=np.where(flag,self.ai,ni)
        scores=np.maximum(nm+bias,self.am)-np.logaddexp(0.,nz+bias)
        best=scores.max(1)
        win=np.where(scores==best[:,None],who,2**30).min(1)
        if self.ri is not None:
            win=np.where((self.rm>best)|((self.rm==best)&(self.ri<win)),self.ri,win)
        return win

def tune(model,L,e,values):
    # First three draws on calibration queries alone.
    assert len(values)==3
    ctx=Context(model,L,e.Xsel)
    sel=Selector(ctx)
    def grid(arm,items):
        order=list(items);scores={k:0. for k in order}
        for val in values:
            for scale in dict.fromkeys(t[0] for t in order):
                cache=sel.prepare(val[arm]*scale)
                for sc,bi in order:
                    if sc!=scale: continue
                    pred=sel.predict(cache,bi)
                    scores[(sc,bi)]+=sum(f1s(e.ysel,pred,L.n,L.k))/6
        best=max(scores.values())
        return next((s,b,scores[s,b]) for s,b in order if scores[s,b]>=best-1e-9)
    T,delta,_=grid('OFF',product([model.tau0*i for i in [1.,.5,2.]],[0.,-2.,2.]))
    results={}
    for arm in ['OFF','MAP','PP','PP0']:
        a,b,score=grid(arm,[(T*s,delta+beta) for s,beta in GRID])
        results[arm]=dict(scale=a,bias=b,T=T,delta=delta,s=a/T,beta=b-delta,sel_balanced=score)
        # Verify selected calibration by direct full scoring.
        direct=np.mean([np.mean(f1s(e.ysel,ctx.scores(v[arm]*a+b).argmax(1),L.n,L.k)) for v in values])
        assert abs(direct-score)<1e-8
    return results

def metrics(y,hat,n,k):
    q=y>=n
    new,old=f1s(y,hat,n,k)
    return dict(new_f1=new,old_f1=old,balanced=.5*(new+old),
        new_acc=100.*(hat[q]==y[q]).mean(),old_acc=100.*(hat[~q]==y[~q]).mean(),
        new_to_old=100.*(hat[q]<n).mean(),old_to_new=100.*(hat[~q]>=n).mean())

def decompose(score,L):
    # No y here. Old leaves are singletons. New leaves are grouped by immediate parent.
    win=score.argmax(1)
    gid=np.r_[np.arange(L.n),L.n+L.assign]
    group=gid[win]
    ranks=np.empty((len(win),L.g),np.int32)
    for i,ids in enumerate(L.j):
        idx=ids+L.n
        ranks[:,i]=idx[score[:,idx].argmax(1)]
    return win,group,ranks

def mix(group,ranks,n):
    hat=group.copy()
    changed=np.where(group>=n)[0]
    hat[changed]=ranks[changed,group[changed]-n]
    return hat

def audit_draw(ctx,L,settings,vals,y,info):
    n,k=L.n,L.k
    dec={}; absolute=[];inter=[]
    gid=np.r_[np.arange(n),n+L.assign]
    gold=gid[y]
    q=np.where(y>=n)[0]
    for arm in ['OFF','MAP','PP','PP0','PP_shared']:
        v=vals['PP' if arm=='PP_shared' else arm]
        st=settings['OFF' if arm=='PP_shared' else arm]
        sc=ctx.scores(st['scale']*v+st['bias'])
        if ctx.kind=='global':sc-=logsumexp(sc,axis=1,keepdims=True)
        assert np.isfinite(sc).all() and np.max(np.abs(logsumexp(sc,axis=1)))<1e-8
        hat,group,ranks=dec[arm]=decompose(sc,L)
        assert np.array_equal(mix(group,ranks,n),hat)
        local=ranks[q,gold[q]-n]==y[q]
        assert np.all(~(hat[q]==y[q])|local)
        m=metrics(y,hat,n,k)
        hit=100.*local.mean()
        absolute.append(dict(info,arm=arm,**m,local_acc=hit,lost_after_local=hit-m['new_acc'],
            group_acc_new=100.*(group[q]==gold[q]).mean(),nll=float(-sc[np.arange(len(y)),y].mean())))
    assert np.array_equal(dec['PP'][2],dec['PP_shared'][2])
    if info['K']==1:
        # For a uniform prior, the one-shot resultant norm is constant.
        assert np.array_equal(dec['PP0'][2],dec['OFF'][2])
    for ref,arm in [('OFF','PP'),('MAP','PP'),('OFF','MAP'),('OFF','PP0'),('PP0','PP'),('OFF','PP_shared')]:
        z0,z1=dec[ref],dec[arm]
        d00,d11=z0[0],z1[0]
        d01=mix(z0[1],z1[2],n)
        d10=mix(z1[1],z0[2],n)
        for zz,hh in [(z0,d01),(z1,d10)]:
            assert np.array_equal(gid[hh],zz[1])
            assert np.array_equal(zz[0][zz[1]<n],hh[zz[1]<n])
        mm=[metrics(y,x,n,k) for x in (d00,d01,d10,d11)]
        for a,b in [(0,1),(2,3)]:
            for col in ('old_f1','old_acc','old_to_new','new_to_old'):assert mm[a][col]==mm[b][col]
        for name,r in zip(('00','01','10','11'),mm):
            inter.append(dict(info,ref=ref,arm=arm,state=name,**r))
    return absolute,inter
