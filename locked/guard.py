"""Orchestration checks. No model selection or scoring in this module."""
from pathlib import Path
import shutil,hashlib,json,zipfile
from itertools import product

def resume(out,inputs,version):
    out.mkdir(parents=True,exist_ok=True)
    marker=out/'revision_id.txt'
    if marker.exists() and marker.read_text().strip()!=version:raise RuntimeError('Different code lock in output')
    if not marker.exists() and any(out.iterdir()):raise RuntimeError('Unversioned checkpoint')
    marker.write_text(version)
    roots=[q.parent for q in inputs.rglob('htc_reviewed/revision_id.txt') if q.read_text().strip()==version] if inputs.exists() else []
    if len(roots)>1:raise RuntimeError('Attach only the latest checkpoint of this notebook.')
    if not roots:return 0
    src=roots[0]
    count=0
    for stage in ('A','B'):
        for p in (src/stage/'corpora').glob('*.json'):
            q=out/stage/'corpora'/p.name
            if q.exists() and q.read_bytes()!=p.read_bytes():raise RuntimeError('Corpus version conflict')
            q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
        for meta in sorted((src/stage/'cells').glob('*.json')):
            files=[src/stage/f/(meta.stem+'.npz') for f in ('cells','archive','logits')]+[meta]
            if not all(f.exists() for f in files):continue
            if (out/meta.relative_to(src)).exists():continue
            for f in files:
                q=out/f.relative_to(src);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,q)
            count+=1
    return count

def complete(d):
    meta=json.loads((d/'admission.json').read_text())
    if len(set(meta['chosen']))!=2:raise RuntimeError('Expected two corpora')
    expected={f'{n}_{e}_{part}_s{s}' for n,e,part,s in product(meta['chosen'],['minilm','bge'],['local','global','cosine'],range(5))}
    for sub,ext in [('cells','json'),('cells','npz'),('archive','npz'),('logits','npz')]:
        found={p.stem for p in (d/sub).glob('*.'+ext)}
        if expected!=found:raise RuntimeError(f'Incomplete or stale {d.name}/{sub}: missing {len(expected-found)}, unexpected {len(found-expected)}')
    if not (d/'tables/verdict.json').exists():raise RuntimeError('No summary')
    return True

def accept_a(a,ack=''):
    complete(a)
    t=a/'tables'; r=json.loads((t/'reproduction.json').read_text())
    if r.get('rows')!=1200:raise RuntimeError('Expected 1200 stage A comparisons')
    token=hashlib.sha256((t/'reproduction_means.csv').read_bytes()).hexdigest()
    ok=r['paper_precision_match'] or (ack==token)
    if not ok:
        print('REVIEW A. Stage B was not started by this run. Review reproduction_means.csv and reproduction_pairs.csv.gz.\nA review identifier:', token)
    (t/'review_gate.json').write_text(json.dumps(dict(paper_precision_match=r['paper_precision_match'],acknowledged=bool(ack==token),reference=token,allow_B=ok),indent=1))
    return ok

def pack(base,out,kit,cache):
    for part in ('A','B'):complete(out/part)
    if not json.loads((out/'A/tables/review_gate.json').read_text())['allow_B']:raise RuntimeError('Stage A not reviewed')
    def write(name,files):
        dst=base/name
        tmp=dst.with_suffix('.building')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p,q in files:z.write(p,q)
            for f in ['LOCK.sha256','PLAN_FA.md','AMENDMENT_FA.md']:z.write(kit/f,f)
        with zipfile.ZipFile(tmp) as z:
            if len(z.namelist())!=len(files)+3:raise RuntimeError('Archive check failed')
        tmp.replace(dst);print(name,round(dst.stat().st_size/1e6,1),'MB')
    items=[(p,p.relative_to(out)) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix in ('.json','.npz','.gz','.csv')]
    emb=[cache/f'emb_{n}_{e}.npz' for d in ('A','B') for n in json.loads((out/d/'admission.json').read_text())['chosen'] for e in ('minilm','bge')]
    if not all(f.is_file() for f in emb):raise RuntimeError('Missing embeddings')
    write('HTC_Final_Archive.zip',[(p,q) for p,q in items if p.parent.name in ('archive','corpora')]+[(p,'embeddings/'+p.name) for p in emb])
    write('HTC_Final_Logits.zip',[(p,q) for p,q in items if p.parent.name=='logits'])
    write('HTC_Final_Results.zip',[(p,q) for p,q in items if p.parent.name not in ('archive','logits')])
