"""Recount, tables and, for stage B, the locked verdict. python summarize.py A|B OUT"""
import itertools,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student
ROOT=Path(__file__).resolve().parent; sys.path[:0]=[str(ROOT/'confirm'/'lib'),str(ROOT/'confirm'),str(ROOT)]
from config import ENCODERS,SPLITS
from fconfig import *
from parts import STATES,COMP,shapley
PARTS=('local','global','cosine'); MET=['new','base','balanced','H','Acc','base_to_new','new_to_base','to_old_sibling']
HYP={'H1':('linear','rank_own','rank_shuffled'),'H2':('linear','rank_own','proto'),'H3':('cosine','teen_chosen+rank','teen_chosen')}
def f1(y,p,k):return 200*np.bincount(y[y==p],minlength=k)/np.maximum(np.bincount(y,minlength=k)+np.bincount(p,minlength=k),1)
def contrast(M,fam,a,b,metrics=('new','balanced','H','Acc','base')):
    """Unit: class split, after averaging draws, control draws, encoders and hosts."""
    X=M.xs(fam,level='family'); d=X.xs(a,level='arm').subtract(X.xs(b,level='arm')).dropna(subset=['new']); out=[]
    for (c,K),g in d.groupby(['corpus','shots']):
        for m in metrics:
            s=g[m].groupby('split').mean(); h=student.ppf(.975,len(s)-1)*s.std(ddof=1)/np.sqrt(len(s)); cell=g[m].groupby(['encoder','part']).mean()
            out.append(dict(family=fam,corpus=c,shots=K,a=a,b=b,metric=m,diff=s.mean(),lo=s.mean()-h,hi=s.mean()+h,split_wins=int((s>1e-9).sum()),split_losses=int((s<-1e-9).sum()),cell_wins=int((cell>1e-9).sum()),cells=len(cell),smallest_split=s.min(),largest_split=s.max()))
    return out
def bootstrap(out,ds,K=1,draw_count=BOOT,check_only=False):
    """Resampled query documents: one weight per document in all splits, encoders and classifiers, so a false positive moves with its source. Supports and models are fixed."""
    res=[]
    for c in ds:
        u=json.loads((out/'corpora'/(c+'.json')).read_text())
        W=np.empty((draw_count+1,len(u['cls'])),dtype='f4'); W[0]=1
        rng=np.random.default_rng(BOOT_SEED)
        for first in range(0,draw_count+1,128):
            chunk=W[first:first+128]; chunk[:]=rng.poisson(1.,size=chunk.shape)
        W[0]=1; acc={h:[] for h in HYP}
        for e,p,s in itertools.product(ENCODERS,PARTS,SPLITS):
            z=np.load(out/'cells'/f'{c}_{e}_{p}_s{s}.npz'); y=z['y'].astype(int); n=int(z['nold']); N=len(z['par']); w=W[:,z['q']]; hot=lambda v:np.eye(N,dtype='f4')[v][:,n:]; Y=hot(y); pos=None if check_only else w@Y; arms=z[f'K{K}_arms'].tolist()
            if check_only:
                # Same Poisson document weights. Sparse count accumulation for the supplementary stability check.
                from scipy.sparse import csr_matrix
                wc=np.ascontiguousarray(w.T)
                pos=(csr_matrix(Y.T)@wc).T
            def f(v):
                q=hot(v)
                if check_only:
                    den=pos+(csr_matrix(q.T)@wc).T
                    tp=(csr_matrix((q*Y).T)@wc).T
                else:
                    den=pos+w@q; tp=w@(q*Y)
                return np.where(den>0,200*tp/np.maximum(den,1e-9),0).mean(1)
            for P in z[f'K{K}'].astype(int):
                from functools import lru_cache
                @lru_cache(maxsize=8)
                def g(a):
                    choices=[i for i,x in enumerate(arms) if (x.startswith('rank_shuffled') if a=='rank_shuffled' else x==a)]
                    assert len(choices)==(SHUFFLES if a=='rank_shuffled' else 1)
                    return np.mean([f(P[i]) for i in choices],0)
                for h,(fam,a,b) in HYP.items():
                    if (fam=='cosine')==(p=='cosine'):acc[h].append((s,g(a)-g(b)))
        for h in HYP:
            v=np.mean([np.mean([x for t,x in acc[h] if t==s],0) for s in SPLITS],0)
            lo,hi=(float(x) for x in np.quantile(v[1:],[.025,.975]))
            res.append(dict(hypothesis=h,corpus=c,shots=K,diff=float(v[0]),lo=lo,hi=hi,bound=min(lo,2*float(v[0])-hi)))
    return pd.DataFrame(res)
def main(stage,out):
    out=Path(out); T=out/'tables'; T.mkdir(exist_ok=True); ds=json.loads((out/'admission.json').read_text())['chosen']; want=list(itertools.product(ds,ENCODERS,PARTS,SPLITS)); name=lambda w:out/'cells'/('%s_%s_%s_s%d'%w); miss=[w for w in want if not name(w).with_suffix('.json').exists()]
    if miss:sys.exit(f'STAGE {stage} INCOMPLETE: {len(want)-len(miss)} of {len(want)} cells. No table is written.')
    rows,cal=[],[]
    for w in want:
        d=json.loads(name(w).with_suffix('.json').read_text()); z=np.load(name(w).with_suffix('.npz')); y=z['y'].astype(int); n=int(z['nold']); k=len(z['par']); R=pd.DataFrame(d['rows']).assign(corpus=w[0],encoder=w[1],part=w[2],split=w[3],family='cosine' if w[2]=='cosine' else 'linear'); assert not R.duplicated(['shots','draw','arm']).any(); Q=R.set_index(['shots','draw','arm'])[['new','base']]
        for K in SHOTS[stage]:
            for j,P in enumerate(z[f'K{K}'].astype(int)):
                for a,p in zip(z[f'K{K}_arms'].tolist(),P):q=f1(y,p,k); r=Q.loc[(K,j,a)]; assert abs(q[n:].mean()-r.new)<1e-9 and abs(q[:n].mean()-r.base)<1e-9
            for a,v in d['info'][f'cal{K}'].items():cal.append(dict(corpus=w[0],encoder=w[1],part=w[2],split=w[3],shots=K,rows=a,scale=v[0],offset=v[1],value=v[2],edge=v[3],omega=d['info']['alpha'],teen=d['info'].get(f'teen{K}')))
        rows.append(R)
    R=pd.concat(rows,ignore_index=True); st=R.arm.str.startswith('state_'); R[~st].round(6).to_csv(T/'scores.csv.gz',index=False); pd.DataFrame(cal).to_csv(T/'calibration.csv',index=False); key=['family','corpus','shots','encoder','part','split']
    if stage=='A':
        from checks_final import reproduction
        reproduction(R,T,ROOT/'expected.csv')
    # Preserve reachability flags and exclude unmatched values from comparisons.
    mm=R[R.arm.str.startswith('match_')].copy()
    pairkeys=key+['draw']
    if len(mm):
        ref=R[R.arm=='rank_own'][pairkeys+['new','base']].rename(columns={'new':'ref_new','base':'ref_base'})
        mm=mm.merge(ref,on=pairkeys,validate='many_to_one')
        mm['paired_gap_new']=mm.ref_new-mm.new
        mm['paired_gap_base']=mm.ref_base-mm.base
        mm.to_csv(T/'matched_by_draw.csv.gz',index=False)
        mm.groupby(['corpus','part','encoder','shots','arm']).agg(attempts=('new','size'),reached=('new','count'),gap_new=('paired_gap_new','mean'),gap_base=('paired_gap_base','mean')).to_csv(T/'matched_coverage.csv')
        # Suppress summary contrasts for any corpus/shot/scale with incomplete coverage.
        ok=mm.groupby(['corpus','shots','arm']).new.transform('count')==mm.groupby(['corpus','shots','arm']).new.transform('size')
        valid=set(map(tuple,mm.loc[ok,['corpus','shots','arm']].values.tolist()))
        drops=R.arm.str.startswith('match_') & ~pd.Series([v in valid for v in zip(R.corpus,R.shots,R.arm)],index=R.index)
        R=R.loc[~drops].copy(); st=R.arm.str.startswith('state_')
    # four components
    S=R[st]; V=S.groupby(key+['draw','arm'])[['new','base','balanced','Acc']].first().unstack('arm'); sh=[]
    for ix,r in V.iterrows():
        for m in ('new','base','balanced','Acc'):
            v={s:r[(m,'state_'+s)] for s in STATES}; c=shapley(v); assert abs(c.sum()-(v['1111']-v['0000']))<1e-8; sh.append(dict(zip(key+['draw'],ix),metric=m,total=v['1111']-v['0000'],**dict(zip(COMP,c))))
    H=pd.DataFrame(sh); H.round(6).to_csv(T/'components_by_draw.csv.gz',index=False); h1=H.groupby(['family','part','corpus','shots','metric','split'])[['total',*COMP]].mean(); h2=h1.groupby(['family','part','corpus','shots','metric']).agg(['mean','min','max']); h2.columns=['_'.join(c) for c in h2.columns]; h2.to_csv(T/'components.csv'); S.groupby(['family','part','corpus','shots','arm'])[['new','base','balanced','Acc']].mean().to_csv(T/'states.csv')
    # arms
    L=R[~st].copy(); L['arm']=L.arm.str.replace(r'^rank_(wrong|random|shuffled)\d$',r'rank_\1',regex=True); M=L.groupby(key+['arm'])[MET].mean(); M.groupby(['family','part','corpus','shots','arm']).mean().to_csv(T/'means_by_part.csv'); M.groupby(['family','corpus','shots','arm']).mean().to_csv(T/'means.csv')
    c=[]; arms=lambda f:sorted(set(L[L.family==f].arm))
    for f in ('linear','cosine'):
        for a in arms(f):
            if a!='proto':c+=contrast(M,f,a,'proto')
    for a in arms('linear'):
        if a not in ('rank_own','proto'):c+=contrast(M,'linear','rank_own',a)
    for q in ROUTE[1:-1]:c+=contrast(M,'linear',f'route_{q:g}+rank',f'route_{q:g}')
    c+=contrast(M,'cosine','teen_chosen+rank','teen_chosen')+contrast(M,'cosine','teen_0.5+rank','teen_0.5')+contrast(M,'cosine','teen_chosen+rank','proto+rank')+contrast(M,'cosine','teen_chosen','proto+rank'); D=pd.DataFrame(c).drop_duplicates(['family','corpus','shots','a','b','metric']); D.to_csv(T/'contrasts.csv',index=False)
    o=L[L.arm.isin(['proto','rank_own','full','proto+rank','teen_chosen','teen_chosen+rank'])].groupby(['family','corpus','shots','arm'])[['new','repair','ceiling']].mean(); o.to_csv(T/'ceilings.csv')
    B=bootstrap(out,ds); B.to_csv(T/'bootstrap.csv',index=False)
    v={}
    for hyp,(f,a,b) in HYP.items():
        x=D[(D.family==f)&(D.a==a)&(D.b==b)&(D.metric=='new')&(D.shots==1)].set_index('corpus'); y=B[B.hypothesis==hyp].set_index('corpus'); assert len(x)==len(ds); r={n:dict(difference=float(x.loc[n,'diff']),split_wins=int(x.loc[n,'split_wins']),document_bootstrap=[round(y.loc[n,'lo'],3),round(y.loc[n,'hi'],3)],lower_bound_used=float(y.loc[n,'bound'])) for n in ds}
        for n in ds:assert abs(x.loc[n,'diff']-y.loc[n,'diff'])<1e-3
        ok=all(z['difference']>0 and z['split_wins']>=SPLIT_WINS and z['lower_bound_used']>0 for z in r.values()); yes,no=('confirmed','not confirmed') if stage=='B' else ('same direction','not the same direction'); v[hyp]=dict(status=yes if ok else no,useful_size=all(z['difference']>=USEFUL for z in r.values()),corpora=r)
    v['parent information helps ranking (H1 and H2)']=yes if v['H1']['status']==v['H2']['status']==yes else no; v['H3 may be read']=v['parent information helps ranking (H1 and H2)']==yes; v['stage']='B, confirmatory' if stage=='B' else 'A, exploratory: the same quantities on corpora scored before, not a test'
    if stage=='B' and not v['H3 may be read']:
        v['H3']['status']='gated - descriptive only'
        for h in ('H1','H2'):
            if v[h]['status']=='confirmed':v[h]['status']='individual criteria met only - joint claim not confirmed'
    if stage=='B':
        # This additional interval is NOT an input to the verdict.
        repeat=bootstrap(out,ds,draw_count=10000,check_only=True)
        repeat.to_csv(T/'sensitivity_only_10000.csv',index=False)
    (T/'verdict.json').write_text(json.dumps(v,indent=1)); pd.set_option('display.width',220); pd.set_option('display.max_rows',500)
    print(D[(D.metric=='new')&(D.shots==1)][['family','corpus','a','b','diff','lo','hi','split_wins','cell_wins','cells']].round(2).to_string(index=False)); print('\nFOUR COMPONENTS, one shot, new-leaf macro-F1, full prior minus prototype'); x=h1.reset_index(); print(x[(x.metric=='new')&(x.shots==1)].groupby(['part','corpus'])[['total',*COMP]].mean().round(2)); print('\nFIXED-GROUP CEILINGS'); print(o.round(2)); print(json.dumps(v,indent=1))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
