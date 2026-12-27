"""One cell of the run: a corpus, an encoder, a class split and a classifier. Returns metric rows, stored predictions, settings and the numerical archive."""
from common import *
from parts import *
from fconfig import *
from scoring import estimate
from model4 import Layout,Context
from types import SimpleNamespace as NS
rowset=lambda R,al,P:{f'route_{q:g}':unit(R+q*al*P) for q in ROUTE}
sums=lambda E,S,c:unit((E[S].astype('f4')-c).astype('f4')).sum(1)
ARC='f4'
def normal(z):s=logsumexp(z,axis=1); return z-s[:,None],s
def compact(arc,n):
    """Split the archive: models and settings; raw scores. Old-leaf columns are stored once and again only where they change (local softmax of a receiving parent). Exact."""
    L=[k for k in arc if k.startswith('logits_')]; o=arc[L[0]][:,:n]; r=dict(old=o)
    for k in L:c=np.flatnonzero((arc[k][:,:n]!=o).any(0)); r[k+'_cols'],r[k]=c.astype('i2'),np.column_stack((arc[k][:,c],arc[k][:,n:]))
    r.update({k:v for k,v in arc.items() if k.startswith('logsum_')}); return {k:v for k,v in arc.items() if k[:4]!='logi' and k[:6]!='logsum'},r
def restore(r,key):
    """Raw scores of all leaves for one stored rule; subtract logsum for normalized log-probabilities."""
    o,c,v=r['old'].copy(),r[key+'_cols'],r[key]; o[:,c]=v[:,:len(c)]; return np.column_stack((o,v[:,len(c):]))
def draws(a,new,k,m):
    for j in range(min(m,min(len(a.fit[c]) for c in new)//k)):yield np.stack([a.fit[c][j*k:(j+1)*k] for c in new])
class Book:
    def __init__(s,y,n,par,sib):s.y,s.n,s.par,s.sib,s.rows,s.keep=y,n,par,sib,[],[]
    def add(s,k,d,arm,p,D=None,keep=False,ceil=False):
        H=100*np.mean(np.where(s.sib,D[s.y>=s.n],-9e9).argmax(1)==s.y[s.y>=s.n]-s.n) if D is not None else np.nan; r=dict(shots=k,draw=d,arm=arm,**metrics(p,s.y,s.n,len(s.par),s.par,H))
        if ceil:r['repair'],r['ceiling']=ceilings(s.y,p,s.par,s.n)
        s.rows.append(r)
        if keep:s.keep.append((k,d,arm,p.astype('i2')))
    def stored(s):
        o={}
        for k in dict.fromkeys(x[0] for x in s.keep):
            arms=list(dict.fromkeys(x[2] for x in s.keep if x[0]==k)); D=sorted({x[1] for x in s.keep if x[0]==k}); t={(x[1],x[2]):x[3] for x in s.keep if x[0]==k}; o[f'K{k}']=np.stack([np.stack([t[d,m] for m in arms]) for d in D]); o[f'K{k}_arms']=np.array(arms)
        return o
def setting(E,a):
    n=len(a.old); par=np.unique([parent(c) for c in a.old+a.new],return_inverse=True)[1]; return n,par,Book(a.y,n,par,par[n:][None]==par[a.y[a.y>=n]][:,None])
def linear(E,a,h,shots):
    folds,m=models(E,a,h); L=m.L; n,par,B=setting(E,a); y=a.y; new=y>=n; tau=m.host.tau0; X=np.concatenate([E[a.fit[c]] for c in a.old]).astype('f4')-m.c; Y=np.repeat(np.arange(n),[len(a.fit[c]) for c in a.old]); g,allP,leaf,w=parent_dirs(X,Y,a.old)
    for f in folds:f.sel=Selector(f.ctx)
    ctx=Context(m.host,L,(E[a.Q].astype('f4')-m.c).astype('f4')); zero=np.zeros((len(y),n)); rk=lambda D:decompose(np.column_stack((zero,D)),L)[2]; own=np.stack([m.P[L.assign==i][0] for i in range(L.g)]); der=derangements(a.tag,a.s,L.u,SHUFFLE_SEED,SHUFFLES)
    ctl=controls(a.tag,a.s,L.u,L.assign,g,allP,leaf,w); ctl.update({f'shuffled{i}':own[p][L.assign] for i,p in enumerate(der)}); info=dict(alpha=m.alpha,kappa=m.kappa,tau=m.tau,tau0=tau,host=m.host._digest(),shuffles=[p.tolist() for p in der],best_step=m.host.info['best_step'])
    arc=dict(W=m.host.W,b=m.host.b,centre=m.c.astype('f4'),parent_directions=own.astype('f4'),leaf_centres=leaf.astype('f4'))
    for k,nd in shots.items():
        T={}
        for f in folds:
            wt=1./np.bincount(f.y)[f.y]
            for S in draws(a,f.new,k,nd):
                for x,W in rowset(sums(E,S,f.c),f.alpha,f.P).items():
                    D=f.ctx.x@W.T
                    def prep(s,D=D,f=f):
                        c=f.sel.prepare(D*s*f.host.tau0); return lambda b:f.sel.predict(c,b)
                    T.setdefault(x,[]).append((f.y,f.L.n,f.L.k,wt,prep))
        cal={x:search(t) for x,t in T.items()}; info[f'cal{k}']=cal
        for d,S in enumerate(a.S[k]):
            R=sums(E,S,m.c); W=rowset(R,m.alpha,m.P); D={x:ctx.x@v.T for x,v in W.items()}; Z={x:ctx.scores(D[x]*cal[x][0]*tau+cal[x][1]) for x in W}; G={x:decompose(z,L)[1] for x,z in Z.items()}; g0=G['route_0']; Dw=D['route_1']; true=rk(Dw); plain=rk(D['route_0'])
            B.add(k,d,'proto',mix(g0,plain,n),D['route_0'],True,True); B.add(k,d,'rank_own',mix(g0,true,n),Dw,True,True); B.add(k,d,'routing_only',mix(G['route_1'],plain,n),D['route_0'],True); B.add(k,d,'full',mix(G['route_1'],true,n),Dw,True,True)
            for q in ROUTE[1:-1]:x=f'route_{q:g}'; B.add(k,d,x+'+rank',mix(G[x],true,n),Dw); B.add(k,d,x,mix(G[x],rk(D[x]),n),D[x])
            sib=unit(np.stack([R[L.assign==i].sum(0) for i in range(L.g)]))[L.assign]
            for x,v in {**ctl,'siblings':sib,**nearest(R,L.assign,leaf,w,g,L.u)}.items():Dx=ctx.x@unit(R+m.alpha*v).T; p=mix(g0,rk(Dx),n); assert np.array_equal(np.minimum(p,n),np.minimum(g0,n)); B.add(k,d,'rank_'+x,p,Dx,x.startswith('shuffled'))
            r0=100*np.mean(g0[~new]>=n)                                                     # base-to-new rate of the prototypes; uses labels, a diagnostic
            for s in dict.fromkeys(MATCH+(cal['route_0'][0],)):
                c=[]
                for o in study.OFFSETS:p=mix(decompose(ctx.scores(Dw*s*tau+o),L)[1],true,n); f=f1s(y,p,len(par)); c.append((100*np.mean(p[~new]>=n),f[n:].mean(),f[:n].mean()))
                c=np.array(c)
                assert (np.diff(c[:,0])>=0).all()
                reached=bool(c[0,0]<=r0<=c[-1,0])
                # At a repeated rate keep the largest offset, consistently with the previous scan.
                use=np.r_[c[1:,0]!=c[:-1,0],True]
                e=[np.interp(r0,c[use,0],c[use,i]) if reached else np.nan for i in (1,2)]
                B.rows.append(dict(shots=k,draw=d,arm=f'match_{s:g}' if s in MATCH else 'match_proto_scale',new=e[0],base=e[1],balanced=np.mean(e),base_to_new=r0 if reached else np.nan,reached=reached,target=r0,attained_min=c[0,0],attained_max=c[-1,0]))
                if s==cal['route_0'][0] and s in MATCH and not any(r['arm']=='match_proto_scale' and r['shots']==k and r['draw']==d for r in B.rows):B.rows.append({**B.rows[-1],'arm':'match_proto_scale'})
            lp=[normal(Z[x]) for x in ('route_0','route_1')]; st=states(lp[0][0],lp[1][0],par,n)
            for s,arm in (('0000','proto'),('0001','rank_own'),('1110','routing_only'),('1111','full')):assert np.array_equal(st[s],next(p for kk,dd,aa,p in reversed(B.keep) if (kk,dd,aa)==(k,d,arm)))
            for s,p in st.items():B.add(k,d,'state_'+s,p)
            for x,z,l in zip(('proto','full'),(Z['route_0'],Z['route_1']),lp):arc[f'logits_K{k}_d{d}_{x}']=z.astype(ARC); arc[f'logsum_K{k}_d{d}_{x}']=l[1].astype('f4')
    return B.rows,B.stored(),info,arc
def cosine(E,a,shots):
    """All rows in one cosine classifier; the old rows are class means."""
    n,par,B=setting(E,a); y=a.y; ck=[]
    def world(old,new):
        docs=[a.fit[c] for c in old]; D=np.concatenate(docs); Y=np.repeat(np.arange(len(old)),list(map(len,docs))); c=E[D].astype('f4').mean(0,dtype='f8'); X=(E[D].astype('f4')-c).astype('f4'); ann=[parent(v)+f'/arrival_{i}' for i,v in enumerate(new)]; L=Layout(NS(old=old,new=ann)); pr,P=estimate(NS(old=old,new=ann,Xtr=X,ytr=Y),L)
        return NS(old=old,new=new,c=c,L=L,alpha=pr['alpha'],P=P,B=unit(parent_dirs(X,Y,old)[2]))
    rowsets=lambda R,m:{'proto':unit(R),'full':unit(R+m.alpha*m.P),**{f'teen_{w:g}':unit(teen(R,m.B,w)) for w in TEEN_W}}
    folds=[]
    for o,nw in a.folds:m=world(o,nw); q=[a.cq[c] for c in o+nw]; m.y=np.repeat(np.arange(len(q)),list(map(len,q))); m.Q=unit(E[np.concatenate(q)].astype('f4')-m.c); m.wt=1./np.bincount(m.y)[m.y]; folds.append(m)
    m=world(a.old,a.new); L=m.L; Q=unit(E[a.Q].astype('f4')-m.c); old=LOGIT*Q@m.B.T; zero=np.zeros((len(y),n)); info=dict(alpha=m.alpha); arc=dict(old_rows=m.B.astype('f4'),centre=m.c,parent_directions=m.P)
    def pred(b,z):
        i,j=b.argmax(1),z.argmax(1); r=np.arange(len(b)); u,v=b[r,i],z[r,j]; nn=b.shape[1]; return lambda s:(lambda o:np.where(u>=v*s+o,i,nn+j))
    for k,nd in shots.items():
        T={}
        for f in folds:
            b=LOGIT*f.Q@f.B.T
            for S in draws(a,f.new,k,nd):
                for x,W in rowsets(sums(E,S,f.c),f).items():T.setdefault(x,[]).append((f.y,f.L.n,f.L.k,f.wt,pred(b,LOGIT*f.Q@W.T)))
        cal={x:search(t) for x,t in T.items()}; tuned=max((x for x in cal if x.startswith('teen_')),key=lambda x:cal[x][2]); assert tuned.startswith('teen_'); info[f'cal{k}']=cal; info[f'teen{k}']=tuned
        for d,S in enumerate(a.S[k]):
            R=sums(E,S,m.c); W=rowsets(R,m); D={x:LOGIT*Q@v.T for x,v in W.items()}; Z={x:np.column_stack((old,D[x]*cal[x][0]+cal[x][1])) for x in W}; true=decompose(np.column_stack((zero,D['full'])),L)[2]
            for x,src in {'proto':'proto','full':'full','teen_0.5':'teen_0.5','teen_chosen':tuned}.items():
                p,gr,_=decompose(Z[src],L); keep=x in ('proto','teen_chosen','full'); B.add(k,d,x,p,D[src],keep,x!='full')
                if x!='full':B.add(k,d,x+'+rank',mix(gr,true,n),D['full'],keep)
            lp=[normal(Z[x]) for x in ('proto','full')]; st=states(lp[0][0],lp[1][0],par,n)
            for s,p in st.items():B.add(k,d,'state_'+s,p)
            st_teen=Z[tuned]; arc[f'logits_K{k}_d{d}_teen_chosen']=st_teen.astype(ARC); arc[f'logsum_K{k}_d{d}_teen_chosen']=logsumexp(st_teen,axis=1).astype('f4')
            for x,l in zip(('proto','full'),lp):arc[f'logits_K{k}_d{d}_{x}']=Z[x].astype(ARC); arc[f'logsum_K{k}_d{d}_{x}']=l[1].astype('f4')
    return B.rows,B.stored(),info,arc
