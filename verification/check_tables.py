"""Audit J.UCS tables against HTC_Final_Results.zip. Python 3.10+, numpy, pandas, scipy.
Usage: python check_tables.py HTC_Final_Results.zip TEX_DIRECTORY OUTPUT.csv
The program never extracts the archive or loads pickled objects. Use the original trusted archive.
No fitting, calibration, model choice, or data download. Bootstrap seed and repetitions follow the archive.
"""
from pathlib import Path
import csv, itertools, io, json, sys, re, hashlib, zipfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
archive,src,outfile=map(Path,sys.argv[1:4])
z=zipfile.ZipFile(archive)
print("archive",hashlib.sha256(archive.read_bytes()).hexdigest())
C=['arxiv','nhtsa','osha','cap']
A=['proto','rank_own','routing_only','full']
E=['minilm','bge']
P=['local','global']
def stage(c):
    return 'A' if c in C[:2] else 'B'
def load(c,e,p,s):
    path=f'{stage(c)}/cells/{c}_{e}_{p}_s{s}'
    with np.load(io.BytesIO(z.read(path+'.npz')),allow_pickle=False) as v:
        return {k:v[k] for k in v.files},json.loads(z.read(path+'.json'))
def bootstrap(c):
    # Weight all documents once per replicate, reuse for every occurrence of that document.
    size=len(json.loads(z.read(f'{stage(c)}/corpora/{c}.json'))['cls'])
    W=np.random.default_rng(26122026).poisson(1,(2001,size)).astype('f4').T.copy()
    W[:,0]=1
    deltas={k:[] for k in (['rank-full','rank-proto'] if stage(c)=='A' else ['H1','H2','H3'])}
    for s in range(5):
        v,_=load(c,'bge','global',s)
        y=v['y'].astype(int)
        n=int(v['nold'])
        m=len(v['par'])
        wt=W[v['q']]
        def count(val,ok):
            j=np.where(ok&(val>=n))[0]
            return csr_matrix((np.ones(len(j),dtype='f4'),(val[j]-n,j)),shape=(m-n,len(y)))@wt
        T=count(y,y>=n)
        def score(pred):
            b=count(pred,pred>=n)
            a=count(pred,pred==y)
            return (200*a/np.maximum(T+b,1)).mean(0,dtype=np.float64)
        per={key:[] for key in deltas}
        for e,p in itertools.product(E,P+(['cosine'] if stage(c)=='B' else [])):
            v,_=load(c,e,p,s)
            assert np.array_equal(v['y'],y) and np.array_equal(wt,W[v['q']])
            for draw in v['K1']:
                d=dict(zip(v['K1_arms'],draw))
                if p=='cosine':
                    per['H3'].append(score(d['teen_chosen+rank'])-score(d['teen_chosen']))
                else:
                    own=score(d['rank_own'])
                    if stage(c)=='A':
                        per['rank-full'].append(own-score(d['full']))
                        per['rank-proto'].append(own-score(d['proto']))
                    else:
                        per['H1'].append(own-np.mean([score(d['rank_shuffled'+str(i)]) for i in range(5)],axis=0))
                        per['H2'].append(own-score(d['proto']))
        for key in deltas:
            deltas[key].append(np.mean(per[key],axis=0))
    for key,vec in deltas.items():
        a=np.mean(vec,axis=0)
        lo,hi=np.percentile(a[1:],[2.5,97.5])
        wins=int(np.sum(np.array(vec)[:,0]>0))
        criterion=a[0]>0 and wins>=4 and (stage(c)=='A' or min(lo,2*a[0]-hi)>0)
        print(c,key,a[0],wins,lo,hi,'passes numeric criteria',criterion)
        yield key,[a[0],lo,hi,wins]
B={}
for c in C:
    B[c]=dict(bootstrap(c))
metrics=['new','base','balanced','H','Acc','base_to_new','new_to_base']
dest=['Acc','new_sib','new_other','old_sib','old_other','new_reached']
records=[]
cells=0
comparisons=0
for c,e,p,s in itertools.product(C,E,P+['cosine'],range(5)):
    v,d=load(c,e,p,s)
    n=int(v['nold'])
    par=v['par']
    y=v['y'].astype(int)
    T=np.bincount(y,minlength=len(par))
    new=y>=n
    old=~new
    def group(pred):
        return np.where(pred<n,pred,n+par[pred])
    def f1(pred):
        return 200*np.bincount(y[y==pred],minlength=len(par))/(T+np.bincount(pred,minlength=len(par)))
    for row in d['rows']:
        records.append(dict(c=c,e=e,p=p,s=s,**row))
    for k in ([1,5] if stage(c)=='A' else [1,5,10]):
        for i,draw in enumerate(v['K'+str(k)]):
            pred=dict(zip(v['K'+str(k)+'_arms'],draw))
            if p!='cosine':
                assert np.array_equal(group(pred['proto']),group(pred['rank_own']))
                assert np.array_equal(group(pred['routing_only']),group(pred['full']))
                comparisons+=2*len(y)
            for arm,t in pred.items():
                f=f1(t)
                r=next(a for a in d['rows'] if a['shots']==k and a['draw']==i and a['arm']==arm)
                assert abs(r['new']-f[n:].mean())<1e-8 and abs(r['base']-f[:n].mean())<1e-8
                cells+=1
                if arm not in A or p=='cosine': continue
                same=par[y]==par[t]
                reached=new & (t>=n) & same
                def rate(mask):
                    return 100*mask[new].mean()
                vals=[rate(y==t),rate((y!=t)&same&(t>=n)),rate(~same&(t>=n)),rate(same&(t<n)),rate(~same&(t<n)),rate(reached)]
                rdata=next(rec for rec in reversed(records) if rec['shots']==k and rec['draw']==i and rec['arm']==arm)
                rdata.update(zip(dest,vals))
                rdata.update(new=f[n:].mean(),base=f[:n].mean(),balanced=(f[n:].mean()+f[:n].mean())/2,base_to_new=100*(t[old]>=n).mean(),new_to_base=rate(t<n))
                if arm!='proto': continue
                # Repair keeps all off-route prototype destinations. The ceiling may reassign them.
                repair=f1(np.where(reached,y,t))[n:].mean()
                R=np.bincount(y[reached],minlength=len(par))
                best=0
                for u in np.unique(par[n:]):
                    g=np.where(par[n:]==u)[0]+n
                    b=np.sum((t>=n)&(par[t]==u)&~reached)
                    clean=200*R[g]/(T[g]+R[g])
                    loss=clean-200*R[g]/(T[g]+R[g]+b)
                    best+=clean.sum()-loss.min()
                rdata.update(repair=repair,ceiling=best/(len(par)-n))
print('prediction vectors',cells,'linear group decisions checked',comparisons)
raw=pd.DataFrame(records)
raw['arm']=raw.arm.str.replace(r'(rank_(?:shuffled|wrong|random))\d+',r'\1',regex=True)
q=raw[raw.p!='cosine']
def average(df,*keys):
    return df.groupby(list(keys)).mean(numeric_only=True)
G=average(q,'c','shots','arm')
one=q[q.shots==1]
L=average(one,'c','e','p','arm')
S=average(one,'c','s','arm').new.unstack()
V=average(raw[(raw.p=='cosine')&(raw.shots==1)],'c','s','arm').new.unstack()
gains=S.rank_own-S.full
print('one-shot split wins',sum(gains>0),'of',len(gains),'cell wins',(average(one,'c','s','p','e','arm').new.unstack().eval('rank_own - full')>0).sum())
rows=[]
def check(name,fn,entries,cnts=None):
    txt=(src/(fn+'.tex')).read_text()
    printed=re.findall(r'[+-]?\d+\.\d+',txt)
    if name=='8':
        txt='\n'.join(t for t in txt.splitlines() if '&' in t and t.split('&')[0].strip() in ('Prototype','Full prior','TEEN, 0.5','TEEN, chosen'))
        printed=re.findall(r'[+-]?\d+\.\d+',txt.replace('TEEN, 0.5','TEEN'))
    assert len(printed)==len(entries),(name,len(printed),len(entries))
    if cnts is not None:
        splits=re.findall(r'(?<!\d)([0-5])/5',txt)
        assert len(splits)==len(cnts),(name,splits,len(cnts))
        printed+=splits
        entries+=cnts
    for st,(label,x) in zip(printed,entries):
        n=len(st.split('.')[1]) if '.' in st else 0
        ok=abs(float(st)-x)<.5*10**(-n)+1e-9
        rows.append((name,label,st,float(x),int(ok)))
        if not ok: print('MISMATCH',name,label,st,x)
    print('table',name,len(entries))
out=[]; counts=[]
for names,keys in [(C[:2],['rank-full','rank-proto']),(C[2:],['H1','H2','H3'])]:
    for key,c in itertools.product(keys,names):
        v=B[c][key]
        out.extend((f'{c} {key} {metric}',x) for metric,x in zip(['difference','low','high'],v))
        counts.append((c+' '+key+' wins',v[3]))
check('3','tab_locked_j',out,counts)
def shots(c):
    return [1,5] if stage(c)=='A' else [1,5,10]
for multi in (False,True):
    out=[(f'{c} K{k} {a} {m}',G.loc[(c,k,a),m]) for c in C for k in shots(c) if (k>1)==multi for a in A for m in metrics]
    check('S44' if multi else '4','tab_main4_shots' if multi else 'tab_main4_j',out)
check('5','tab_dest4',[(f'{c} {a} {m}',G.loc[(c,1,a),m]) for c in C for a in ['proto','rank_own','full'] for m in dest])
out=[]
for c in C:
    for k in shots(c):
        v=G.loc[c,k,'proto']
        r=G.loc[(c,k,'rank_own'),'new']
        out.extend((f'{c} K{k} {m}',x) for m,x in zip(['prototype','rank','repair','ceiling','repair share','ceiling share'],[v.new,r,v.repair,v.ceiling,100*(r-v.new)/(v.repair-v.new),100*(r-v.new)/(v.ceiling-v.new)]))
check('6','tab_ceil4_j',out)
out=[];counts=[]
for a,c in itertools.product(['rank_own','rank_shuffled','rank_wrong','rank_random','rank_global','rank_siblings','rank_near_group','rank_near_leaf'],C):
    dif=S.loc[c,a]-S.loc[c,'proto']
    out.append((c+' '+a,dif.mean()))
    counts.append((c+' '+a+' wins',(dif>0).sum()))
check('7','tab_dirs_j',out,counts)
out=[];counts=[]
for a,c in itertools.product(['proto','full','teen_0.5','teen_chosen'],C):
    out.append((c+' '+a,V.loc[c,a].mean()))
    if a!='full':
        dif=V.loc[c,a+'+rank']-V.loc[c,a]
        out.append((c+' '+a+' step',dif.mean()))
        counts.append((c+' '+a+' wins',(dif>0).sum()))
check('8','tab_pub4_j',out,counts)
check('S43','tab_cells4',[(f'{c} {e} {p} {a}',L.loc[(c,e,p,a),'new']) for c,e,p,a in itertools.product(C,E,P,A)])
with outfile.open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['table','item','printed','recomputed_or_aggregated','matches_precision'])
    w.writerows(rows)
print('checked',len(rows),'differences',sum(1-r[-1] for r in rows))
sys.exit(int(any(r[-1]==0 for r in rows)))
