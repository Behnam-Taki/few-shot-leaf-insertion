"""Stage A reference audit. Structural checks always precede scoring of B."""
import json
import numpy as np
import pandas as pd

def reproduction(R,T,reference):
    e=pd.read_csv(reference).rename(columns={'host':'part'})
    e['arm']=e.arm.map(dict(A='proto',B='rank_own',F='full'))
    keys=['corpus','encoder','part','split','shots','draw','arm']
    q=R[R.part.isin(['local','global']) & R.arm.isin(e.arm.unique())]
    g=e.merge(q[keys+['new','base']],how='outer',on=keys,validate='one_to_one',indicator=True,suffixes=('_was',''))
    if len(e)!=1200 or len(g)!=len(e) or not (g['_merge']=='both').all():raise RuntimeError('Reference pairing failed')
    cols=['new','base']
    if not np.isfinite(g[cols+[m+'_was' for m in cols]].values).all():raise ValueError('Nonfinite A metric')
    g.to_csv(T/'reproduction_pairs.csv.gz',index=False)
    fields=['corpus','shots','arm']
    avg=g.groupby(fields)[cols+[m+'_was' for m in cols]].mean().reset_index()
    ok=True;rep=dict(rows=len(g))
    for m in cols:
        diff=(g[m+'_was']-g[m]).abs()
        avg['abs_delta_'+m]=(avg[m+'_was']-avg[m]).abs()
        rep[m]=dict(within_1e_5=int((diff<1e-5).sum()),max_abs_difference=float(diff.max()))
        ok=ok and bool((avg[m].round(2)==avg[m+'_was'].round(2)).all())
    rep['paper_precision_match']=ok
    avg.to_csv(T/'reproduction_means.csv',index=False)
    (T/'reproduction.json').write_text(json.dumps(rep,indent=1))
    print('REPRODUCTION',rep,flush=True)
    print(avg.round(5).to_string(index=False),flush=True)
