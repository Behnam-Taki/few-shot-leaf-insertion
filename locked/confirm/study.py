"""Four decisions from two row types. route = who picks the group, rank = who picks the child inside a new group.
A cosine/cosine | B cosine/prior | G prior/cosine | F prior/prior. B - F differs in the routing alone."""
import itertools,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'lib'))
from types import SimpleNamespace as NS
import numpy as np
from hosts4 import fit_host4
from model4 import Layout,Context,GRID,unit
from scoring import estimate,decompose,mix
from config import *
from roles import parent
OFFSETS=np.round(np.arange(-14,14.01,.25),2)
def f1s(y,p,k,w=None):
    w=np.ones(len(y)) if w is None else w; d=np.bincount(y,w,k)+np.bincount(p,w,k)
    return np.divide(200*np.bincount(y,w*(y==p),k),d,out=np.zeros(k),where=d>0)
def rows(S,alpha,P):
    """S: leaves x shots x dim. Prototype direction and the mode of the vMF posterior with the parent direction as prior."""
    R=unit(S).sum(1); return unit(R),unit(R+alpha*P)
def fit(E,old,ann,ids,ck,h,seed):
    g=lambda i:E[np.asarray(i)].astype('f4'); all_=np.concatenate(ids); y=np.repeat(np.arange(len(old)),list(map(len,ids)))
    c=g(all_).mean(0,dtype='f8'); X=(g(all_)-c).astype('f4'); host=fit_host4(h,old,X,y,(g(ck)-c).astype('f4'),np.arange(len(old)),seed,HOST_STEPS)
    L=Layout(NS(old=old,new=ann)); pr,P=estimate(NS(old=old,new=ann,Xtr=X,ytr=y),L)
    return NS(host=host,L=L,c=c,alpha=pr['alpha'],kappa=pr['kappa'],tau=pr['tau'],P=P)
def models(E,a,h):
    ck=dict(zip(a.old,a.ck)); folds=[]
    for f,(o,n) in enumerate(a.folds):
        m=fit(E,o,n,[a.fit[c] for c in o],[ck[c] for c in o],h,12000+f); q=[a.cq[c] for c in o+n]
        m.y=np.repeat(np.arange(len(q)),list(map(len,q))); m.ctx=Context(m.host,m.L,(E[np.concatenate(q)].astype('f4')-m.c).astype('f4')); m.new=n; folds.append(m)
    ann=[parent(c)+f'/arrival_{i}' for i,c in enumerate(a.new)]            # names of new leaves are never used
    return folds,fit(E,a.old,ann,[a.fit[c] for c in a.old],a.ck,h,1000)
def calibrate(E,a,folds,k):
    """Scale and offset for each row type separately, on base leaves held out of the inner hosts."""
    T=[[],[]]
    for m in folds:
        for j in range(min(SHOTS.get(k,7),min(len(a.fit[c]) for c in m.new)//k)):
            S=np.stack([E[a.fit[c][j*k:(j+1)*k]].astype('f4')-m.c for c in m.new]).astype('f4')
            for t,W in zip(T,rows(S,m.alpha,m.P)):t.append((m,m.ctx.x@W.T))
    out=[]
    for t in T:
        def value(s,b):
            v=[]
            for m,D in t:
                w=1./np.bincount(m.y)[m.y]; f=f1s(m.y,m.ctx.scores(D*s*m.host.tau0+b).argmax(1),m.L.n+m.L.k,w); v.append(.5*(f[:m.L.n].mean()+f[m.L.n:].mean()))
            return float(np.mean(v))
        def pick(o):
            z=[(s,b,value(s,b)) for s,b in o]; best=max(x[2] for x in z); return next(x for x in z if x[2]>=best-1e-9)
        s0,b0,_=pick(itertools.product(COARSE_MULT,COARSE_BIAS)); s,b,v=pick([(s0*x,b0+e) for x,e in GRID])
        edge=s0 in (min(COARSE_MULT),max(COARSE_MULT)) or b0 in (min(COARSE_BIAS),max(COARSE_BIAS)); out.append((s,b,v,edge))
    return out
def metrics(p,y,n,k,par,H):
    new=y>=n; f=f1s(y,p,k); wp=par[p]!=par[y]
    acc=100*np.mean(p[new]==y[new])
    return dict(new=f[n:].mean(),base=f[:n].mean(),balanced=.5*(f[n:].mean()+f[:n].mean()),H=H,Acc=acc,L=H-acc,base_to_new=100*np.mean(p[~new]>=n),new_to_base=100*np.mean(p[new]<n),wrong_parent_new=100*np.mean(wp[new]),acc_base=100*np.mean(p[~new]==y[~new]))
def score(E,a,h,shots=SHOTS):
    folds,m=models(E,a,h); L=m.L; n=L.n; N=n+L.k; y=a.y; new=y>=n; par=np.unique([parent(c) for c in a.old+a.new],return_inverse=True)[1]
    ctx=Context(m.host,L,(E[a.Q].astype('f4')-m.c).astype('f4')); sib=par[n:][None]==par[y[new]][:,None]; out,pred=[],{}; info=dict(alpha=m.alpha,kappa=m.kappa,tau=m.tau,host=m.host._digest())
    zero=np.zeros((len(y),n))
    for k in shots:
        cal=calibrate(E,a,folds,k); info[f'cal{k}']=dict(cosine=cal[0],prior=cal[1]); P=[]
        for d,S in enumerate(a.S[k]):
            W=rows((E[S].astype('f4')-m.c).astype('f4'),m.alpha,m.P); D=[ctx.x@w.T for w in W]
            rk=[decompose(np.column_stack((zero,x)),L)[2] for x in D]
            H=[100*np.mean(np.where(sib,x[new],-9e9).argmax(1)==y[new]-n) for x in D]
            Z=[ctx.scores(x*c[0]*m.host.tau0+c[1]) for x,c in zip(D,cal)]; g=[decompose(z,L)[1] for z in Z]; shared=decompose(ctx.scores(D[1]*cal[0][0]*m.host.tau0+cal[0][1]),L)[1]
            arms=dict(A=(mix(g[0],rk[0],n),H[0]),B=(mix(g[0],rk[1],n),H[1]),G=(mix(g[1],rk[0],n),H[0]),F=(mix(g[1],rk[1],n),H[1]),F_shared=(mix(shared,rk[1],n),H[1]))
            assert np.array_equal(arms['A'][0],Z[0].argmax(1)) and np.array_equal(arms['F'][0],Z[1].argmax(1))
            assert np.array_equal(np.minimum(arms['A'][0],n),np.minimum(arms['B'][0],n))    # base decisions of A and B are identical
            r0=100*np.mean(arms['A'][0][~new]>=n); c=[]
            for o in OFFSETS:                                                                # prior routing read at the Base->New rate of A
                q=mix(decompose(ctx.scores(D[1]*cal[1][0]*m.host.tau0+cal[1][1]+o),L)[1],rk[1],n); f=f1s(y,q,N); c.append((100*np.mean(q[~new]>=n),f[n:].mean(),f[:n].mean()))
            c=np.array(c); arms_m=(np.interp(r0,c[:,0],c[:,1]),np.interp(r0,c[:,0],c[:,2]))
            for arm,(p,hh) in arms.items():out.append(dict(shots=k,draw=d,arm=arm,**metrics(p,y,n,N,par,hh)))
            out.append(dict(shots=k,draw=d,arm='F_matched',new=arms_m[0],base=arms_m[1],balanced=np.mean(arms_m),base_to_new=r0))
            P.append([arms[x][0] for x in ('A','B','G','F','F_shared')])
        pred[f'K{k}']=np.array(P,'i2')
    return out,pred,info
