"""Roles inside one corpus: new leaves, base leaves, queries, supports and three base-only calibration folds."""
import hashlib,json
from types import SimpleNamespace as NS
import numpy as np
from config import *
def parent(c):return c.rsplit('/',1)[0]
def split(classes,cls,tag,s,spec=SPEC,shots=SHOTS):
    seed=int(hashlib.sha256(json.dumps([SPLIT_BASE,tag,s]).encode()).hexdigest()[:16],16); rng=np.random.default_rng(seed)
    cls=np.asarray(cls); docs={c:np.flatnonzero(cls==i) for i,c in enumerate(classes)}; new=[]
    for g in sorted(set(map(parent,classes))):
        cs=[c for c in classes if parent(c)==g]
        if len(cs)>=5:new+=rng.permutation(cs)[:max(2,round(len(cs)/3))].tolist()
    new=sorted(map(str,new)); old=sorted(set(classes)-set(new)); r={c:rng.permutation(docs[c]) for c in old+new}
    q,cq=spec['q'],spec['cq']; a=NS(tag=tag,s=s,old=old,new=new)
    a.Q=np.concatenate([r[c][:q] for c in old+new]); a.y=np.repeat(np.arange(len(old+new)),q)
    a.S={k:np.array([[r[c][q+j*k:q+(j+1)*k] for c in new] for j in range(m)]) for k,m in shots.items()}
    assert all(x.shape==(shots[k],len(new),k) for k,x in a.S.items()) and max(k*m for k,m in shots.items())<=spec['sup']
    a.ck=np.array([r[c][q] for c in old]); a.cq={c:r[c][q+1:q+1+cq] for c in old}; a.fit={c:r[c][q+1+cq:] for c in old}
    a.folds=[]; order={g:rng.permutation([c for c in old if parent(c)==g]).tolist() for g in sorted(set(map(parent,old)))}
    for f in range(spec['folds']):
        out=[]
        for g,cs in order.items():
            m=max(1,round(len(cs)/4))
            if len(cs)>=4:out+=[cs[(f*m+i)%len(cs)] for i in range(m)]
        a.folds.append((sorted(set(old)-set(out)),sorted(out)))
    use=[a.Q,a.ck]+[a.cq[c] for c in old]+[a.fit[c] for c in old]; u=np.concatenate(use); assert len(set(u.tolist()))==len(u)
    sup={int(i) for x in a.S.values() for i in x.ravel()}; assert not sup&set(u.tolist())
    assert set(map(parent,new))<=set(map(parent,old)) and all(set(map(parent,n))<=set(map(parent,o)) for o,n in a.folds)
    a.receiving=len(set(map(parent,new)))
    a.sig=hashlib.sha256(json.dumps([old,new,a.Q.tolist(),{k:v.tolist() for k,v in a.S.items()},a.ck.tolist(),{c:v.tolist() for c,v in a.cq.items()},a.folds]).encode()).hexdigest()
    return a
