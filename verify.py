"""Offline checks of the paper's main two stages. Run from a trusted source checkout."""
from pathlib import Path
import os, json, sys, hashlib, subprocess, base64, io, zipfile, re
import numpy as np
import pandas as pd
if not __debug__:
    raise RuntimeError("Run without Python -O. Checks rely on assertions.")
root=Path(__file__).resolve().parent
locked=root/'locked'
result=root/'results/HTC_Final_Results.zip'
checkdir=root/'verification'
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest=(locked/'LOCK.sha256').read_bytes()
assert sha(manifest)=='6b2e12d5b315c76d189a1d891af5728755b9c0ee292027a3232eb679a5a8de19'
assert sha(result.read_bytes())=='2bc7307226abce7f6bfa5ed6fd8b565d9566246a3a25fc8106ee9d1d5ffa7fdb'
nb=json.loads((root/'notebooks/HTC_Final_Kaggle_CAPfix.ipynb').read_text())
assert not any(cell.get('outputs') for cell in nb['cells'])
text=''.join(nb['cells'][1]['source'])
data=re.search(r'^DATA\s*=\s*"""([^"]+)"""',text,re.M)
assert data
with zipfile.ZipFile(io.BytesIO(base64.b64decode(data[1]))) as kit:
    assert manifest==kit.read('LOCK.sha256')
    for row in manifest.decode().splitlines():
        digest,path=row.split('  ')
        b=(locked/path).read_bytes()
        assert b==kit.read(path) and sha(b)==digest,path
print('Verified notebook and',len(manifest.splitlines()),'locked files.',flush=True)
sys.path[:0]=[str(locked),str(locked/'confirm'),str(locked/'confirm/lib')]
import roles
from fconfig import SHOTS
sys.dont_write_bytecode=True
run=root/'build'
run.mkdir(exist_ok=True)
corpus_rows=[]
stage_A=[]
with zipfile.ZipFile(result) as z:
    assert manifest==z.read('LOCK.sha256')
    for doc in ['AMENDMENT_FA.md','PLAN_FA.md']:
        assert (locked/doc).read_bytes()==z.read(doc)
    for stage,c in [('A','arxiv'),('A','nhtsa'),('B','osha'),('B','cap')]:
        u=json.loads(z.read(f'{stage}/corpora/{c}.json'))
        assert sha(json.dumps([u[k] for k in ('classes','labels','cls','ids','hashes')]).encode())==u['info']['table_sha']
        distinct=set()
        assert len(u['cls'])==len(set(u['hashes']))
        stats=set()
        for s in range(5):
            a=roles.split(u['classes'],u['cls'],c,s,shots=SHOTS[stage])
            distinct.update(a.new)
            for k,support in a.S.items():
                assert len(set(support.ravel()))==support.size
                assert not set(a.Q)&set(support.ravel())
            stats.add((a.receiving,len(a.old),len(a.new)))
            for e in ('bge','minilm'):
                for host in ('local','global','cosine'):
                    name=f'{stage}/cells/{c}_{e}_{host}_s{s}'
                    d=json.loads(z.read(name+'.json'))
                    assert d['roles']==a.sig and d['table']==u['info']['table_sha']
                    with np.load(io.BytesIO(z.read(name+'.npz')),allow_pickle=False) as v:
                        assert np.array_equal(v['q'],a.Q) and np.array_equal(v['y'],a.y)
                        assert int(v['nold'])==len(a.old)
                    if stage=='A' and host!='cosine':
                        stage_A.extend(dict(corpus=c,encoder=e,part=host,split=s,**row) for row in d['rows'])
        assert len(stats)==1
        values=[len(u['cls']),len(set(map(roles.parent,u['classes']))),len(u['classes']),*next(iter(stats)),len(distinct)]
        rows=(checkdir/'tables/tab_corpora.tex').read_text().splitlines()
        row=next(x for x in rows if x.split('&')[1].strip().lower()==c)
        printed=list(map(int,re.findall(r'\d+',row.replace(',',''))))
        assert values==printed,(values,printed)
        corpus_rows.extend([('2',c+' '+m,str(n),n,1) for m,n in zip(['documents','parents','leaves','receiving','base','new','distinct'],values)])
print('Verified 120 cell identities, 20 class splits and 28 corpus counts.',flush=True)
import checks_final
checks_final.reproduction(pd.DataFrame(stage_A),run,locked/'expected.csv')
rep=json.loads((run/'reproduction.json').read_text())
assert rep['paper_precision_match'] and rep['new']['within_1e_5']==rep['base']['within_1e_5']==1200
print('Checked stage A pairings.',flush=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
subprocess.run([sys.executable,str(checkdir/'check_tables.py'),str(result),str(checkdir/'tables'),str(run/'detail.csv')],check=True,env=env,cwd=root)
details=pd.read_csv(run/'detail.csv',dtype=str)
allrows=pd.concat([pd.DataFrame(corpus_rows,columns=details.columns).astype(str),details],ignore_index=True)
assert len(allrows)==648 and (allrows.matches_precision=='1').all()
allrows.to_csv(run/'audit.csv',index=False)
print('PASS. See build/audit.csv for 648 values or split counts. H2 on CAP did not pass. H3 is descriptive.')
