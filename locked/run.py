"""python run.py A|B OUT. Every cell: corpus x encoder x split x (local, global, cosine). Finished cells are kept. No score is printed."""
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent; sys.path[:0]=[str(ROOT/'confirm'/'lib'),str(ROOT/'confirm'),str(ROOT)]
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import multiprocessing as mp
import numpy as np
from config import SPLITS,ENCODERS
from fconfig import SHOTS
def lock():
    for r in (ROOT/'LOCK.sha256').read_text().splitlines():
        h,f=r.split('  '); assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f+' was changed after the lock'
def embeddings(n,e):
    from prep import TMP
    E=np.load(TMP/f'emb_{n}_{e}.npz')['emb'].astype('f4'); return E/np.linalg.norm(E,axis=1,keepdims=True)
def work(z):
    stage,out,s,n,e,part,stop=z
    if time.time()>stop:return None
    import cells
    from roles import split
    out=Path(out); u=json.loads((out/'corpora'/(n+'.json')).read_text()); E=embeddings(n,e); sh=SHOTS[stage]; a=split(u['classes'],u['cls'],n,s,shots=sh); t=time.time()
    rows,pred,info,arc=cells.cosine(E,a,sh) if part=='cosine' else cells.linear(E,a,part,sh); f=f'{n}_{e}_{part}_s{s}'; par=np.unique([c.rsplit('/',1)[0] for c in a.old+a.new],return_inverse=True)[1]
    np.savez_compressed(out/'cells'/(f+'.npz'),y=a.y.astype('i2'),nold=len(a.old),par=par.astype('i2'),q=a.Q.astype('i4'),**pred)
    arc,raw=cells.compact(arc,len(a.old)); np.savez(out/'logits'/(f+'.npz'),**raw)
    np.savez_compressed(out/'archive'/(f+'.npz'),y=a.y.astype('i2'),nold=len(a.old),par=par.astype('i2'),queries=a.Q.astype('i4'),leaves=np.array(a.old+a.new),**{f'supports_K{k}':a.S[k].astype('i4') for k in a.S},**arc)
    doc=dict(emb_digest=hashlib.sha256(E.tobytes()).hexdigest(),stage=stage,corpus=n,encoder=e,part=part,split=s,roles=a.sig,table=u['info']['table_sha'],info=info,rows=rows,seconds=round(time.time()-t,1)); g=out/'cells'/(f+'.tmp'); g.write_text(json.dumps(doc,default=float)); g.rename(g.with_suffix('.json')); return f,doc['seconds']
def main(stage,out):
    lock()
    if os.environ.get('HTC_TEST_MODEL'):raise RuntimeError('Test-model override is disabled.')
    out=Path(out); [(out/x).mkdir(exist_ok=True) for x in ('cells','archive','logits')]; begin=time.time(); stop=begin+3600*float(os.environ.get('HTC_HOURS','5')); ds=json.loads((out/'admission.json').read_text())['chosen']
    # Validate all reusable records. The JSON marker is written last.
    for n in ds:
        tab=json.loads((out/'corpora'/(n+'.json')).read_text())['info']['table_sha']
        for e in ENCODERS:
            sha=hashlib.sha256(embeddings(n,e).tobytes()).hexdigest()
            for s in SPLITS:
                for p in ('local','global','cosine'):
                    stem=f'{n}_{e}_{p}_s{s}'
                    path=out/'cells'/(stem+'.json')
                    if not path.exists():continue
                    doc=json.loads(path.read_text())
                    if (doc['stage'],doc['corpus'],doc['encoder'],doc['part'],doc['split'],doc['table'],doc['emb_digest'])!=(stage,n,e,p,s,tab,sha):
                        raise RuntimeError('Resume mismatch in '+stem+'. Check source version, encoder and GPU.')
                    for sub in ('archive','logits','cells'):
                        if not (out/sub/(stem+'.npz')).is_file():raise RuntimeError('Incomplete saved cell '+stem)
    todo=[(stage,str(out),s,n,e,p,stop) for s in SPLITS for p in ('local','global','cosine') for n in ds for e in ENCODERS]; todo=[z for z in todo if not (out/'cells'/f'{z[3]}_{z[4]}_{z[5]}_s{z[2]}.json').exists()]; late=0
    if not todo:return
    with mp.get_context('spawn').Pool(int(os.environ.get('HTC_WORKERS',min(4,os.cpu_count())))) as pool:
        for i,r in enumerate(pool.imap_unordered(work,todo),1):
            if r is None:late+=1; continue
            print(f'[{stage} {i}/{len(todo)}] {r[0]} {r[1]} s | {(time.time()-begin)/60:.0f} min so far, about {(time.time()-begin)/i*(len(todo)-i)/60:.0f} left',flush=True)
    if late:
        print('TIME LIMIT: partial checkpoint. No next stage or final ZIP. Resume with this output as input.')
        sys.exit(75)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
