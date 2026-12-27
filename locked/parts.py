"""Four components of a leaf decision, exact ceilings at fixed groups, and the control directions that are new in this run."""
import itertools
import numpy as np
from scipy.special import logsumexp
from common import unit
STATES=[''.join(map(str,b)) for b in itertools.product((0,1),repeat=4)]
COMP=('parent mass','new share','peak','order')
def factors(lp,par,n):
    """lp: normalized log-probabilities, queries x leaves (old first). Returns per parent the log mass, the log shares, the sorted-peak of the new children and their winner."""
    P=int(par.max())+1; q=len(lp); mass=np.empty((q,P)); new=np.full((q,P),-np.inf); old=np.empty((q,P)); peak=np.full((q,P),-np.inf); who=np.full((q,P),-1); xi=np.empty((q,n))
    for u in range(P):
        o=np.flatnonzero(par[:n]==u); j=np.flatnonzero(par[n:]==u)+n; lo=logsumexp(lp[:,o],1); xi[:,o]=lp[:,o]-lo[:,None]
        if len(j):
            ln=logsumexp(lp[:,j],1); mass[:,u]=np.logaddexp(lo,ln); new[:,u]=ln-mass[:,u]; w=lp[:,j].argmax(1); who[:,u]=j[w]; peak[:,u]=lp[np.arange(q),j[w]]-ln
        else:mass[:,u]=lo
        old[:,u]=lo-mass[:,u]
    return mass,new,old,peak,who,xi
def states(lp0,lp1,par,n):
    """Hard predictions in the 16 states abcd: a parent mass, b new share, c peak of the conditional distribution, d order of the new siblings (0 prototype rows, 1 parent-informed rows)."""
    F=factors(lp0,par,n),factors(lp1,par,n); assert np.allclose(F[0][5],F[1][5],atol=1e-6); xi=F[0][5]; P=F[0][0].shape[1]; r=np.arange(len(lp0)); out={}
    for a,b,c in itertools.product((0,1),repeat=3):
        z=np.column_stack((F[a][0][:,par[:n]]+F[b][2][:,par[:n]]+xi,F[a][0]+F[b][1]+F[c][3])); w=z.argmax(1)
        for d in (0,1):out[f'{a}{b}{c}{d}']=np.where(w<n,w,F[d][4][r,np.maximum(w-n,0)])
    assert np.array_equal(out['0000'],lp0.argmax(1)) and np.array_equal(out['1111'],lp1.argmax(1)); return out
def shapley(v):
    """v: state -> number. Mean change over the 24 orders in which the four components can be switched."""
    s=np.zeros(4)
    for order in itertools.permutations(range(4)):
        x=[0]*4
        for i in order:
            a=v[''.join(map(str,x))]; x[i]=1; s[i]+=v[''.join(map(str,x))]-a
    return s/24
def ceilings(y,p,par,n):
    """New-leaf macro-F1 if every query that reached its own new group were ranked correctly: the other queries stay (repair), or are placed where they cost least (exact maximum)."""
    N=len(par); g=(p>=n)&(par[p]==par[y])&(y>=n); f=lambda q:200*np.bincount(y[y==q],minlength=N)/np.maximum(np.bincount(y,minlength=N)+np.bincount(q,minlength=N),1); repair=f(np.where(g,y,p))[n:].mean(); tot=0.
    for u in np.unique(par[n:]):
        L=np.flatnonzero(par[n:]==u)+n; r=np.array([(g&(y==l)).sum() for l in L]); m=np.array([(y==l).sum() for l in L]); b=((p>=n)&(par[p]==u)&~g).sum(); best=200*r/(r+m); tot+=best.sum()-(best-200*r/(r+m+b)).min()
    return repair,tot/(N-n)
def derangements(tag,s,u,seed,k):
    """k exchanges of the parents' directions among the receiving parents; no parent keeps its own."""
    rng=np.random.default_rng([seed,sum(map(ord,tag)),s]); out=[]
    while len(out)<k:
        p=rng.permutation(len(u))
        if (p!=np.arange(len(u))).all():out.append(p)
    return out
def nearest(R,assign,leaf,w,g,u):
    """Directions from the base leaves closest to the supports, as many as the parent has old children: one per group of new siblings, and one per new leaf."""
    c=unit(leaf); size=np.array([(w==g.index(x)).sum() for x in u]); T=np.stack([R[assign==i].sum(0) for i in range(len(u))]); near=lambda v,k:unit(leaf[np.argsort(-(c@unit(v)),kind='stable')[:k]].mean(0))
    return dict(near_group=np.stack([near(T[i],size[i]) for i in range(len(u))])[assign],near_leaf=np.stack([near(R[j],size[assign[j]]) for j in range(len(R))]))
