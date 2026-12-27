"""Corpora of the last run. python corpora_new.py A OUT  rebuilds arXiv and NHTSA; python corpora_new.py B OUT  prepares the two new corpora.
Rules were fixed before any score. OSHA was counted (leaves and documents) before the lock; CAP had not been opened. A source that cannot be read stops the run; the reserve enters only when a corpus fails admission."""
import csv,hashlib,io,json,random,re,sys,time,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent; sys.path[:0]=[str(ROOT/'confirm'/'lib'),str(ROOT/'confirm'),str(ROOT)]
import numpy as np
import prep
from prep import TMP,Unavailable,find
from fconfig import *
csv.field_size_limit(1<<27)
OSHA='https://raw.githubusercontent.com/william-katelan/osha-severe-injury-sql-analysis/1bf2c7eb1ee09c3c176ecca271f2b99201f1e9e7/data/January2015toNovember2025_OSHA.zip'; OSHA_SHA='a3f7f434e200fb956131f12277378e592993a25db3f328716fbece106f846bb0'
CAP='https://minio.la.utexas.edu/compagendas/datasetfiles/US-Legislative_congressional_hearings-21.7%20%281%29.csv'
RESIDUAL=re.compile(r'unspecified|n\.e\.c|not elsewhere|multiple')
def fetch(url,to):
    for i in range(3):
        try:return prep.fetch(url,to)
        except Unavailable as e:
            print('download attempt',i+1,'failed:',str(e)[:300],flush=True)
            if i==2:raise
            time.sleep(20)
def osha():
    """OSHA severe injury reports of 2015-2022 (OIICS 2.01): source of injury. Parent: first two digits of the code. Residual codes are left out."""
    f=find('January2015toNovember2025_OSHA.zip'); z=f[0] if f else fetch(OSHA,TMP/'osha.zip')
    if hashlib.sha256(Path(z).read_bytes()).hexdigest()!=OSHA_SHA:raise Unavailable('the OSHA file is not the one that was fixed')
    a=zipfile.ZipFile(z); R=list(csv.DictReader(io.StringIO(a.read(a.namelist()[0]).decode('utf-8-sig'),newline=''))); code=lambda r:re.sub(r'\.0$','',r['Source'].strip()); R=[r for r in R if int(r['EventDate'].strip()[-4:])<=2022]
    T={}
    for r in R:T.setdefault(code(r),Counter())[' '.join(r['SourceTitle'].lower().split())]+=1
    for i,r in enumerate(R):
        c=code(r); t=T[c].most_common(1)[0][0]
        if len(c)>=3 and c.isdigit() and not RESIDUAL.search(t):yield f"{r['ID'].strip()}#{r['UPA'].strip()}",c[:2],c,r['Final Narrative']
def table(path):
    b=Path(path).read_bytes()
    for enc in ('utf-8-sig','cp1252','latin-1'):
        try:t=b.decode(enc); break
        except UnicodeDecodeError:pass
    return list(csv.DictReader(io.StringIO(t,newline='')))
CAP_SHA="99a1085559d121f29cbdae33329b8ec16158c366d33e06e6542e1142c89374d3"
CAP_TABLE_SHA="260dc9ca5f8cc188da31cf7dd86cdc89578b1be1863b1e8405bcca67f28cb7e7"
def cap():
    """Policy Agendas Project, U.S. congressional hearings: major topic, then subtopic. The residual subtopics 'general' (x00) and 'other' (x99) are left out."""
    f=[p for p in find('*earings*.csv') if 'congressional_hearings-21.7' in p.name.lower()]
    cache=TMP/'cap.csv'
    good=[p for p in f+[cache] if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==CAP_SHA]
    if good:source=good[0]
    elif f or cache.exists():raise Unavailable('CAP 21.7 differs from the verified CSV. Check the input file hash.')
    else:source=fetch(CAP,cache)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=CAP_SHA:raise Unavailable('CAP source changed. Attach the verified 21.7 CSV with Add Input.')
    R=table(source); cols=[c for c in R[0] if c]; norm={re.sub('[^a-z0-9]','',c.lower()):c for c in cols}; print('CAP columns:',cols,flush=True)
    pick=lambda names:next((norm[x] for x in names if x in norm),None)
    # Prefer the US system, as in the original implementation. Never pair across systems.
    systems=[('US',('usmajortopic','usmajortopiccode'),('ussubtopiccode','ussubtopic')),
             ('PAP',('papmajortopic','papmajortopiccode'),('papsubtopiccode','papsubtopic')),
             ('CAP',('majortopic','majortopiccode'),('subtopiccode','subtopic')),
             ('CAP',('capmajortopic','capmajortopiccode'),('capsubtopiccode','capsubtopic'))]
    matches=[(tag,pick(ma),pick(su)) for tag,ma,su in systems if pick(ma) and pick(su)]
    txt=pick(['description','summary','abstract','text','title']); ident=pick(['id','keyid','hearingid'])
    if not matches or not txt:raise Unavailable('CAP: verify major/subtopic pair and text column. Found '+str(cols))
    system,major,sub=matches[0]
    meta=dict(version='21.7',system=system,major=major,sub=sub,text=txt,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    print('CAP schema:',meta,flush=True)
    if (len(R),system,major,sub,txt,ident)!=(103077,'PAP','pap_majortopic','pap_subtopic','description','id'):
        raise Unavailable('Unexpected CAP schema or row count')
    checked=0
    rejected={'nonnumeric_subtopic':0,'parent_mismatch':0}
    mismatches=Counter()
    residual=0;eligible=0
    for i,r in enumerate(R):
        try:
            v=float(r[sub]); c=int(v)
        except (TypeError,ValueError,OverflowError):
            rejected['nonnumeric_subtopic']+=1
            continue
        if v!=c:raise Unavailable('CAP non-integral subtopic')
        if c<100 or c%100 in (0,99):
            residual+=1
            continue
        try:ma=float(r[major])
        except (TypeError,ValueError):raise Unavailable('CAP major topic unreadable at row '+str(i))
        if ma!=c//100:
            rejected['parent_mismatch']+=1
            mismatches[f'{int(ma)} vs {c}']+=1
            continue
        eligible+=1
        if (r[txt] or '').strip():checked+=1
        yield (r[ident] if ident else str(i)),f'{c//100:02d}',f'{c:04d}',r[txt] or ''
    if not checked or eligible!=89765 or rejected!={'nonnumeric_subtopic':1,'parent_mismatch':4}:
        raise Unavailable('Unexpected CAP validation counts. Inspect source before scoring.')
    meta.update(raw_rows=len(R),excluded=rejected,residual_or_out_of_range=residual,eligible_before_text_filters=eligible,conflicting_pairs=dict(mismatches),rule='Drop nonnumeric or parent-inconsistent PAP rows before text filtering. No relabeling.')
    print('CAP AUDIT:',rejected,'eligible before text filters:',eligible,flush=True)
    (TMP/'cap_schema.json').write_text(json.dumps(meta,indent=2))
SOURCES=dict(osha=osha,cap=cap,hupd=prep.hupd)
def build(name,rows):
    """The builder of the confirmatory test. Texts that differ only in digits count as repeated texts."""
    keep=prep.digest; prep.digest=lambda t:keep(re.sub(r'\d+',' ',t))
    try:return prep.build(name,rows)
    finally:prep.digest=keep
def main_b(out):
    out=Path(out); (out/'corpora').mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True); chosen,log=[],[]
    for name in NEW+[RESERVE]:
        if len(chosen)==2:break
        f,g=out/'corpora'/(name+'.json'),TMP/(name+'_texts.json')
        if not (f.exists() and g.exists()):
            print('preparing',name,flush=True)
            try:u,t=build(name,SOURCES[name]())
            except Exception as e:
                print('SOURCE PROBLEM',name,repr(e)[:900],flush=True)
                sys.exit('آماده‌سازی متوقف شد. جزئیات خطا را در خط قبلی ببینید. امتیازدهی شروع نشده است. فقط در صورت خطای دانلود از Add Input استفاده کنید. '+dict(osha=OSHA,cap=CAP).get(name,name))
            if name=='cap' and u['info']['table_sha']!=CAP_TABLE_SHA:
                raise Unavailable('CAP table differs from the verified pre-scoring preparation')
            if f.exists():assert json.loads(f.read_text())['info']['table_sha']==u['info']['table_sha'],name+': the source changed since the first session'
            f.write_text(json.dumps(u)); g.write_text(json.dumps(t))
        u=json.loads(f.read_text())
        if name=='cap':
            if not (TMP/'cap_schema.json').exists():raise Unavailable('Missing CAP audit record')
            table_hash=hashlib.sha256(json.dumps([u[x] for x in ('classes','labels','cls','ids','hashes')]).encode()).hexdigest()
            texts=json.loads(g.read_text())
            digests=[prep.digest(re.sub(r'\d+',' ',t)).hex() for t in texts]
            if not (table_hash==u['info']['table_sha']==CAP_TABLE_SHA and digests==u['hashes']):
                raise Unavailable('CAP cached documents did not match the pre-scoring record')
        log.append(u['info']); print(json.dumps(u['info']),flush=True)
        if u['info']['admitted']:chosen.append(name)
    if (TMP/'cap_schema.json').exists():
        (out/'cap_schema.json').write_bytes((TMP/'cap_schema.json').read_bytes())
    (out/'admission.json').write_text(json.dumps(dict(chosen=chosen,log=log),indent=1))
    if len(chosen)<2:sys.exit('ADMISSION STOPPED: fewer than two corpora are admitted. Nothing of stage B was scored. Send this output.')
    print('ADMITTED:',chosen,flush=True)
def overlap(out):
    """Common papers of the confirmatory arXiv sample and the sample of the episodic study: the earlier loader (at most 100 papers per primary category, seed 0) is run again on today's file."""
    p=Path(out)/'overlap.json'
    if p.exists():return
    f=find('arxiv-metadata-oai-snapshot.json')
    if not f:
        import kagglehub
        f=sorted(Path(kagglehub.dataset_download('Cornell-University/arxiv')).rglob('arxiv-metadata-oai-snapshot.json'))
    rng=random.Random(0); res,seen={}, {}
    with open(f[0],encoding='utf-8') as h:
        for line in h:
            r=json.loads(line); c=(r['categories'].split() or [''])[0]
            if '.' not in c:continue
            n=seen.get(c,0)+1; seen[c]=n; b=res.setdefault(c,[]); row=(prep.key(r['id'])[:32],((r['title'] or '')+'. '+(r['abstract'] or '')).replace('\n',' ').strip())
            if len(b)<100:b.append(row)
            else:
                j=rng.randrange(n)
                if j<100:b[j]=row
    u=json.loads((ROOT/'corpora'/'arxiv.json').read_text()); ids,hs=set(u['ids']),set(u['hashes']); old=[x for b in res.values() for x in b]; per=Counter(u['labels'][c] for c in u['cls'])
    p.write_text(json.dumps(dict(confirmatory=len(ids),earlier=len(old),same_identifier=sum(i in ids for i,_ in old),same_text=sum(prep.digest(t).hex() in hs for _,t in old),expected_from_sampling_rates=round(sum(v*min(1,100/seen[c]) for c,v in per.items() if c in seen),1),note='the source file grows, so the earlier sample is reproduced by its rule, not document by document'),indent=1)); print(p.read_text(),flush=True)
def main_a(out):
    import docs; docs.main(out); overlap(out)
if __name__=='__main__':dict(A=main_a,B=main_b)[sys.argv[1]](sys.argv[2])
