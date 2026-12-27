"""Private-data adapters. The fit interface never includes a test split."""
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import io, hashlib, json
import numpy as np

def must(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()

def array_digest(*arrays):
    h=hashlib.sha256()
    for x in arrays:
        x=np.ascontiguousarray(x)
        h.update(repr((x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()

def rng4(*parts):
    return np.random.default_rng(int(digest_bytes(json.dumps(parts).encode())[:16],16))

@dataclass
class Episode:
    old:list
    new:list
    Xtr:np.ndarray
    ytr:np.ndarray
    Xck:np.ndarray
    yck:np.ndarray
    Xsel:np.ndarray
    ysel:np.ndarray
    Xrep:np.ndarray
    yrep:np.ndarray
    S:np.ndarray
    info:dict

    def audit(self):
        n,k=len(self.old),len(self.new)
        must(n>=2 and k>=1 and len(set(self.old+self.new))==n+k,'Empty/duplicate or overlapping old and new leaves')
        oldparents=set(s.rsplit('/',1)[0] for s in self.old)
        must(all(s.rsplit('/',1)[0] in oldparents for s in self.new),'Novel leaf without old siblings')
        must(self.Xtr.ndim==2 and self.Xtr.shape[1]>0,'Bad feature shape')
        d=self.Xtr.shape[1]
        for tag in ('tr','ck','sel','rep'):
            x,y=getattr(self,'X'+tag),getattr(self,'y'+tag)
            must(x.ndim==2 and x.shape==(len(y),d) and np.isfinite(x).all(),'Invalid features in '+tag)
            must(y.shape==(len(x),) and y.dtype.kind in 'iu','Invalid labels in '+tag)
            r=n if tag in ('tr','ck') else n+k
            must(np.array_equal(np.unique(y),np.arange(r)),'Missing or unexpected class in '+tag)
        must(self.S.ndim==3 and self.S.shape[1:]==(k,d) and len(self.S)>=4 and
             np.isfinite(self.S).all() and (np.linalg.norm(self.S,axis=2)>1e-10).all(),'Bad or empty one-shot support')
        must(np.max(np.abs(self.Xtr.mean(0,dtype=np.float64)))<2e-5,'Features must be centered on old training examples')
        return self

    def fingerprint(self):
        return array_digest(np.asarray(self.old+self.new),self.Xtr,self.ytr,self.Xck,self.yck,
                            self.Xsel,self.ysel,self.Xrep,self.yrep,self.S)

