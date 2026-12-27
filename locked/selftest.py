"""Artificial data only."""
import os,sys
os.environ.setdefault('OMP_NUM_THREADS','1')
import cells; cells.ARC='f8'
from cells import *
import roles,corpora_new,docs,prep,itertools
from collections import Counter
rng=np.random.default_rng(0); d=24; cl=[f'root/p{a:03d}/l{b:03d}' for a in range(5) for b in range(7)]; cls=np.repeat(np.arange(35),24); pm=rng.normal(size=(5,d)); lm=pm[np.arange(35)//7]+.8*rng.normal(size=(35,d)); E=lm[cls]+rng.normal(size=(len(cls),d)); E=(E/np.linalg.norm(E,axis=1,keepdims=True)).astype('f4'); sh={1:7,5:2,10:1}; a=roles.split(cl,cls,'self',0,shots=sh)
for h in ('local','global'):                                                           # the shared arms equal the locked code, decision by decision
    r,p,i,arc=linear(E,a,h,sh); o,q,_=study.score(E,roles.split(cl,cls,'self',0),h,{1:7}); names=p['K1_arms'].tolist()
    core,raw=compact(arc,len(a.old)); assert all(np.array_equal(restore(raw,x),arc[x]) for x in arc if x.startswith('logits_')) and 'W' in core
    for x,j in (('proto',0),('rank_own',1),('routing_only',2),('full',3)):assert np.array_equal(p['K1'][:,names.index(x)],q['K1'][:,j]),x
r,p,i,arc=cosine(E,a,sh); assert {'teen_chosen+rank','state_0101'}<={x['arm'] for x in r}
assert all(i[f'teen{k}'].startswith('teen_') for k in sh)
y=np.array([0,1,2,3,4,4]); par=np.array([0,0,0,0,1]); n=1                                # exact ceiling against all rerankings
for t in range(20):
    pr=rng.integers(5,size=6); g=[[0] if v==0 else np.flatnonzero((par==par[v])&(np.arange(5)>=1)) for v in pr]; f=lambda z:np.mean([200*np.sum((z==l)&(y==l))/(np.sum(y==l)+np.sum(z==l)) for l in range(1,5)]); assert abs(max(f(np.array(z)) for z in itertools.product(*g))-ceilings(y,pr,par,1)[1])<1e-9
x={s:float(rng.normal()) for s in STATES}; assert abs(shapley(x).sum()-(x['1111']-x['0000']))<1e-9
x={s:3.*int(s[2]) for s in STATES}; assert np.allclose(shapley(x),[0,0,3,0])
D=derangements('self',0,list('abcd'),1,5); assert all((q!=np.arange(4)).all() for q in D)
lp=np.log(np.array([[.40,.33,.27]])); lq=np.log(np.array([[.40,.06,.54]])); s=states(lp,lq,np.zeros(3,int),1); assert s['0000'][0]==0 and s['0001'][0]==0 and s['0010'][0]==2-1 and s['1111'][0]==2     # the example of the review: the peak alone changes the group
u,t=corpora_new.build('x',[(str(i),'p','l',f'hearing number {i} on the budget of the national park service and its forests this year') for i in range(5)]); assert u['info']['distinct_texts']==1
print('SELFTEST OK')
