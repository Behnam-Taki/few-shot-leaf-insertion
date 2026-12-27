"""Numerically stable vMF reference for unit-vector one-shot classification.
No labels from evaluation observations are needed. Uniform sphere reference measure.
"""
import numpy as np
from scipy.special import ive, gammaln, hyp0f1
from scipy.optimize import brentq

def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(~np.isfinite(n)) or np.any(n<=1e-12):
        raise ValueError('Undefined unit vector')
    return x/n

def logZ(r,d):
    r=np.asarray(r,float)
    if np.any(r<0) or d<3: raise ValueError('Require r>=0 and d>=3')
    v=d/2-1; q=ive(v,r)
    out=np.empty_like(r)
    ok=(q>1e-275)&np.isfinite(q)&(r>0)
    out[ok]=gammaln(v+1)+v*np.log(2/r[ok])+np.log(q[ok])+r[ok]
    out[~ok]=np.log(hyp0f1(d/2,r[~ok]**2/4))
    if not np.all(np.isfinite(out)): raise ValueError('logZ numerical failure')
    return out

def h(r,d):
    # Input radius r (NOT squared argument u of h in the note)
    if r==0: return 1/d
    v=d/2-1
    i,j=ive(v,r),ive(v+1,r)
    if i>1e-275 and j>1e-275: return float(j/i/r)
    return float(hyp0f1(d/2+1,r*r/4)/hyp0f1(d/2,r*r/4)/d)

def inv_M(r,d):
    if r<=0: return 0.
    if r>=1: raise ValueError('Invalid moment')
    return brentq(lambda x:x*h(x,d)-r,0.,max(2,2*d/(1-r)))

def moments(groups,d):
    """Equal parent, then equal leaf (within) or pair (between) weights.
    groups: list of lists of arrays of training observations, one array per base leaf.
    """
    within=[]; between=[]
    for group in groups:
        if len(group)<2:continue
        means=np.stack([x.mean(0) for x in group])
        within.append(np.mean([(len(x)*np.dot(m,m)-1)/(len(x)-1) for x,m in zip(group,means)]))
        between.append((means@means.T)[np.triu_indices(len(group),1)].mean())
    if not within: raise ValueError('No valid base pairs')
    w,b=map(float,(np.mean(within),np.mean(between)))
    if w<=0:return w,b,0.,0.
    k=inv_M(np.sqrt(min(.999999,w)),d)
    t=inv_M(np.sqrt(np.clip(b/w,0,.999999)),d)
    return w,b,k,t

def conservative_alpha(k,t,d):
    if min(k,t)<=0:return 0.
    delta=h(k+t,d)-h(np.hypot(k+t,k),d)
    ratio=(t/k)*d*delta
    if not np.isfinite(ratio) or ratio<0: raise ValueError('cap calculation failed')
    # half the positive equality root; global theorem requires true m,k,t
    return ratio/(1+2*ratio+np.sqrt(1+8*ratio))

def predictive(X,S,m,k,t):
    # [nq,d], [draws,classes,d], [d]. Omit -log Z(k) common to all candidates.
    d=X.shape[1]
    if t==0 or k==0: # cosine fallback in non-identifiable k=0 case
        return X@S.transpose(0,2,1)
    u=k*S+t*m
    r2=np.sum(u*u,axis=2)[:,None,:]
    both=np.maximum(0,r2+k*k+2*k*(X@u.transpose(0,2,1)))
    return logZ(np.sqrt(both),d)-logZ(np.sqrt(r2),d)
