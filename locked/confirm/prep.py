"""Public sources -> single-path two-level corpora. Rules were fixed on 24 December 2026, before any file was opened.
Texts stay in a private cache outside the results folder. python prep.py OUT"""
import hashlib,heapq,io,json,os,re,sys,tarfile,unicodedata,zipfile
from pathlib import Path
from urllib.request import Request,urlopen
from config import *
import roles
IN=Path(os.environ.get('HTC_INPUT','/kaggle/input')); TMP=Path(os.environ.get('HTC_TEXT_CACHE','/tmp/htc_confirm'))
class Unavailable(Exception):pass
def digest(t):return hashlib.sha1(' '.join(unicodedata.normalize('NFKC',t).lower().split()).encode()).digest()
def key(i):return hashlib.sha256(f'{SALT}|{i}'.encode()).hexdigest()
def find(name):return sorted(IN.rglob(name)) if IN.exists() else []
def fetch(url,to):
    if not to.exists():
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 (HTC research)'}),timeout=300) as r,open(str(to)+'.part','wb') as f:
                while b:=r.read(1<<22):f.write(b)
        except Exception as e:raise Unavailable(f'{url}: {e!r}')
        os.rename(str(to)+'.part',to)
    return to
# --- each source yields (document id, parent, leaf, text)
def arxiv():
    """Papers with exactly one category; archives without subcategories have no dot and are dropped."""
    f=find('arxiv-metadata-oai-snapshot.json')
    if not f:
        try:
            import kagglehub
            f=sorted(Path(kagglehub.dataset_download('Cornell-University/arxiv')).rglob('arxiv-metadata-oai-snapshot.json'))
        except Exception as e:raise Unavailable(f'arXiv: {e!r}')
    if not f:raise Unavailable('arXiv metadata file not found')
    with open(f[0],encoding='utf-8') as h:
        for line in h:
            r=json.loads(line); c=r['categories'].split()
            if len(c)==1 and '.' in c[0]:yield r['id'],c[0].split('.')[0],c[0],(r['title'] or '')+'. '+(r['abstract'] or '')
VIN=re.compile(r'\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8,17}\b'); NUM=re.compile(r'\d+(?:[.,:/-]\d+)*'); URL=re.compile(r'(?i)(?:https?://|www\.)\S+|\S+@\S+')
def mask(t):
    for p in (URL,VIN,NUM):t=p.sub(' [masked] ',t)
    return re.sub(r'(?:\[masked\]\s*){2,}','[masked] ',t)
def nhtsa():
    """Complaints that name exactly one component with at least two levels: system, then component."""
    f=find('FLAT_CMPL.txt'); z=None
    if not f:
        got=find('FLAT_CMPL.zip'); z=got[0] if got else fetch('https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip',TMP/'FLAT_CMPL.zip')
    def read():
        if f:h=open(f[0],encoding='latin-1',newline='\n')
        else:
            a=zipfile.ZipFile(z); n=[x for x in a.namelist() if x.lower().endswith('.txt')]; assert len(n)==1; h=io.TextIOWrapper(a.open(n[0]),encoding='latin-1',newline='\n')
        with h:
            for line in h:
                r=line.rstrip('\r\n').split('\t')
                if len(r)>=20:yield r[1].strip(),r[11].strip().upper(),r[19]
    comp={}
    for i,c,_ in read():comp[i]=c if comp.get(i,c)==c else None
    for i,c,t in read():
        if i and comp[i]:
            p=[x.strip() for x in c.split(':')]
            if len(p)>=2 and p[0] and p[1]:yield i,p[0],p[0]+':'+p[1],mask(t)
def hupd():
    """Reserve. Patent applications of January 2016: IPC class, then IPC subclass of the main label."""
    got=find('sample-jan-2016.tar.gz')
    if not got:
        try:
            from huggingface_hub import hf_hub_download
            got=[Path(hf_hub_download('HUPD/hupd','data/sample-jan-2016.tar.gz',repo_type='dataset'))]
        except Exception as e:raise Unavailable(f'HUPD: {e!r}')
    with tarfile.open(got[0],'r|gz') as t:
        for m in t:
            if m.isfile() and m.name.endswith('.json'):
                r=json.load(t.extractfile(m)); c=str(r.get('main_ipcr_label') or '')
                if re.match(r'[A-H]\d\d[A-Z]',c):yield str(r['application_number']),c[:3],c[:4],(r.get('title') or '')+'. '+(r.get('abstract') or '')
def build(name,rows):
    seen,heap,n={}, {},0
    for i,p,l,t in rows:
        t=' '.join(t.split())
        if len(re.findall(r'[A-Za-z]{2,}',t))<MIN_WORDS:continue
        n+=1; d,k=digest(t),key(i); old=seen.get(d)
        if old is None:seen[d]=(l,k)
        else:
            if old[0]!=l:seen[d]=(None,'')                      # same text, different label: removed everywhere
            elif k<old[1]:seen[d]=(l,k)
            else:continue
        h=heap.setdefault((p,l),[]); item=(-int(k,16),k,d,t)
        if len(h)<400:heapq.heappush(h,item)
        elif item[0]>h[0][0]:heapq.heapreplace(h,item)
    table={}
    for g,h in heap.items():
        z=sorted((k,d,t) for _,k,d,t in h if seen[d]==(g[1],k))[:MAX_DOCS]
        if len(z)>=MIN_DOCS:table[g]=z
    ps=sorted({p for p,_ in table}); classes,labels,cls,ids,hashes,texts=[],[],[],[],[],[]
    for a,p in enumerate(ps):
        for b,g in enumerate(sorted(x for x in table if x[0]==p)):
            classes.append(f'root/p{a:03d}/l{b:03d}'); labels.append(g[1])
            for k,d,t in table[g]:cls.append(len(classes)-1); ids.append(k[:32]); hashes.append(d.hex()); texts.append(t)
    s=roles.split(classes,cls,name,0) if classes and max(sum(c.startswith(f'root/p{a:03d}/') for c in classes) for a in range(len(ps)))>=5 else None
    info=dict(name=name,usable_documents=n,distinct_texts=len(seen),parents=len(ps),leaves=len(classes),documents=len(ids),receiving=s.receiving if s else 0,new_leaves=len(s.new) if s else 0)
    info['admitted']=info['receiving']>=MIN_RECEIVING and info['new_leaves']>=MIN_NEW
    info['table_sha']=hashlib.sha256(json.dumps([classes,labels,cls,ids,hashes]).encode()).hexdigest()
    return dict(info=info,classes=classes,labels=labels,cls=cls,ids=ids,hashes=hashes),texts
SOURCES=dict(arxiv=arxiv,nhtsa=nhtsa,hupd=hupd)
def main(out):
    out=Path(out); (out/'corpora').mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True); chosen=[]; log=[]
    for name in ORDER+[RESERVE]:
        if len(chosen)==2:break
        f,g=out/'corpora'/(name+'.json'),TMP/(name+'_texts.json')
        if not (f.exists() and g.exists()):
            print('preparing',name,flush=True)
            try:u,t=build(name,SOURCES[name]())
            except Unavailable as e:
                log.append(dict(name=name,admitted=False,reason='source unavailable: '+str(e)[:300])); print('UNAVAILABLE',log[-1]['reason'],flush=True); continue
            if f.exists():assert json.loads(f.read_text())['info']['table_sha']==u['info']['table_sha'],name+': the source changed since the first session'
            f.write_text(json.dumps(u)); g.write_text(json.dumps(t))
        u=json.loads(f.read_text()); t=json.loads(g.read_text()); assert [digest(x).hex() for x in t]==u['hashes']
        log.append(u['info']); print(json.dumps(u['info']),flush=True)
        if u['info']['admitted']:chosen.append(name)
    (out/'admission.json').write_text(json.dumps(dict(chosen=chosen,log=log),indent=1))
    if len(chosen)<2:sys.exit('ADMISSION STOPPED: fewer than two corpora are admitted. Nothing was scored. Send this output.')
    print('ADMITTED:',chosen,flush=True)
if __name__=='__main__':main(sys.argv[1])
