import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for p in (ROOT/'confirm'/'lib',ROOT/'confirm',ROOT):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import itertools
import numpy as np
import study
from study import f1s,unit,fit,models
from model4 import GRID
from scoring import Selector,decompose,mix
from config import COARSE_MULT,COARSE_BIAS
from roles import parent
from xconfig import *

def pick(z):
    best=max(x[2] for x in z); return next(x for x in z if x[2]>=best-1e-9)
def edge(s,b):return s in (min(COARSE_MULT),max(COARSE_MULT)) or b in (min(COARSE_BIAS),max(COARSE_BIAS))
def balanced(y,p,n,k,w):
    f=f1s(y,p,n+k,w); return .5*(f[:n].mean()+f[n:].mean())
def search(items):
    """items: list of (y, n, k, weights, predict(scale) -> function of offset). The two-stage search of the confirmatory test."""
    def value(cands):
        v={c:0. for c in cands}
        for y,n,k,w,prep in items:
            for s in dict.fromkeys(c[0] for c in cands):
                g=prep(s)
                for c in cands:
                    if c[0]==s:v[c]+=balanced(y,g(c[1]),n,k,w)
        return [(s,b,v[s,b]/len(items)) for s,b in cands]
    s0,b0,_=pick(value(list(itertools.product(COARSE_MULT,COARSE_BIAS)))); s,b,v=pick(value([(s0*x,b0+e) for x,e in GRID])); return s,b,v,edge(s0,b0)
def metrics(p,y,n,k,par,H):
    r=study.metrics(p,y,n,k,par,H); new=y>=n; same=par[p]==par[y]
    r['to_old_sibling']=100*np.mean((same&(p<n))[new]); return r
def parent_dirs(X,y,old):
    """Direction of every parent of old leaves: normalized mean over its leaves of the mean unit document. Same rule as scoring.estimate."""
    U=unit(X); m=np.stack([U[y==j].mean(0) for j in range(len(old))]); g=sorted(set(map(parent,old))); w=np.array([g.index(parent(c)) for c in old])
    return g,unit(np.stack([m[w==i].mean(0) for i in range(len(g))])),m,w
def teen(R,B,w):
    """Soft calibration of TEEN (official code, soft_calibration): cosine softmax over base prototypes, normalized mixture, fixed shift weight."""
    c=unit(R); z=TEEN_T*c@B.T; z=np.exp(z-z.max(1,keepdims=True)); return (1-w)*c+w*unit(z/z.sum(1,keepdims=True)@B)
def controls(tag,s,receiving,assign,g,P,m,w,n_draws=CONTROL_DRAWS):
    """Directions that replace the parent's: other parents, random groups of old leaves of the same size, one direction for all."""
    rng=np.random.default_rng([CONTROL_SEED,sum(map(ord,tag)),s]); out={}
    for t in range(n_draws):
        W,G=[],[]
        for u in receiving:
            i=g.index(u); W.append(P[rng.choice([j for j in range(len(g)) if j!=i])]); G.append(m[rng.choice(np.flatnonzero(w!=i),(w==i).sum(),replace=False)].mean(0))
        out[f'wrong{t}']=np.stack(W)[assign]; out[f'random{t}']=unit(np.stack(G))[assign]
    out['global']=np.repeat(unit(m.mean(0,keepdims=True)),len(assign),0); return out
