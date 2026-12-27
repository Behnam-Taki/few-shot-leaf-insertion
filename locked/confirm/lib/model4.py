"""Same host score, calibration and prototype operations as the previous development run."""
import itertools
import numpy as np
from scipy.special import logsumexp
from data4 import must

SCALES=(2**-.5,1.,2**.25,2**.5,2.,3.)
BIASES=(-1.,-.5,0.,.5,1.,1.5)
GRID=sorted(itertools.product(SCALES,BIASES),key=lambda p:(abs(np.log2(p[0])),abs(p[1]),*p))
def parent(x): return x.rsplit('/',1)[0]
def unit(x):
    x=np.asarray(x,dtype=np.float64)
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-12)

def f1s(y,p,n,k):
    hit=np.bincount(y[y==p],minlength=n+k)
    den=np.bincount(y,minlength=n+k)+np.bincount(p,minlength=n+k)
    score=200.*hit/np.maximum(den,1)
    return float(score[n:].mean()),float(score[:n].mean())

class Layout:
    def __init__(self,e):
        self.n=len(e.old); self.k=len(e.new)
        self.names=e.old+e.new
        self.parents=np.array(list(map(parent,self.names)))
        self.u=sorted(set(self.parents[self.n:]))
        self.g=len(self.u)
        self.o=[np.flatnonzero(self.parents[:self.n]==u) for u in self.u]
        self.j=[np.flatnonzero(self.parents[self.n:]==u) for u in self.u]
        self.assign=np.empty(self.k,dtype=int)
        for t,idx in enumerate(self.j):
            self.assign[idx]=t
        must(all(len(l)>0 for l in self.o),'All inserted leaves need an existing parent')
        self.groups=[np.r_[o,self.n+j] for o,j in zip(self.o,self.j)]

class Context:
    """One query pool, no labels in score calculation."""
    def __init__(self,m,L,X):
        self.L=L
        self.kind=m.kind
        self.x=np.asarray(X,dtype=np.float64)
        self.old,self.prefix=m.old_scores(self.x,L.names[L.n:])
        if self.kind=='local':
            self.reach=np.column_stack([logsumexp(self.old[:,o],axis=1) for o in L.o])
    def scores(self,terminal):
        """Raw scores for a global host; normalized leaf log-probabilities for a local one."""
        z=np.column_stack((self.old,self.prefix+terminal))
        if self.kind=='local':
            for t,ix in enumerate(self.L.groups):
                z[:,ix]+= (self.reach[:,t]-logsumexp(z[:,ix],axis=1))[:,None]
        return z
    def lp(self,W,b):
        z=self.scores(self.x@W.T+b)
        if self.kind=='global':
            z-=logsumexp(z,axis=1,keepdims=True)
        must(np.max(np.abs(logsumexp(z,axis=1)))<1e-8,'Normalization mismatch')
        return z

def calibrate(e,m,L):
    c=Context(m,L,e.Xsel)
    dots=[c.x@unit(x).T for x in e.S[:3]]
    def evaluate(T,b):
        vals=[]
        for a in dots:
            pred=c.scores(T*a+b).argmax(1)
            vals.append(np.mean(f1s(e.ysel,pred,L.n,L.k)))
        return float(np.mean(vals))
    coarse=[(a,b,evaluate(m.tau0*a,b)) for a,b in itertools.product((1.,.5,2.),(0.,-2.,2.))]
    def pick(values):
        best=max(p[-1] for p in values)
        return next(v for v in values if v[-1]>=best-1.e-9)
    a,delta,_=pick(coarse)
    T=m.tau0*a
    finer=[(s,b,evaluate(T*s,delta+b)) for s,b in GRID]
    s,b,value=pick(finer)
    return dict(T=T,delta=delta,s=s,beta=b,scale=T*s,bias=delta+b,selection_balanced_f1=value,
                coarse=coarse,fine=finer)

