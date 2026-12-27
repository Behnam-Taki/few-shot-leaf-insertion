"""Rebuild the documents of the confirmatory test from the public sources. python docs.py OUT
The kit holds only salted id digests and text hashes. A document is found by its digest; its text must match the stored hash.
A source may have been revised since: then the current text of the same document is used and counted, up to 1% of a corpus. A missing document stops the run."""
import csv,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent; sys.path[:0]=[str(ROOT/'confirm'/'lib'),str(ROOT/'confirm')]
import prep
from prep import TMP,digest,key,mask
from config import ORDER
REV=.01
def arxiv_all():
    """Every arXiv record, whatever its categories are today."""
    f=prep.find('arxiv-metadata-oai-snapshot.json')
    if not f:
        import kagglehub
        f=sorted(Path(kagglehub.dataset_download('Cornell-University/arxiv')).rglob('arxiv-metadata-oai-snapshot.json'))
    with open(f[0],encoding='utf-8') as h:
        for line in h:r=json.loads(line); yield r['id'],(r['title'] or '')+'. '+(r['abstract'] or '')
def nhtsa_all():
    import io,zipfile
    f=prep.find('FLAT_CMPL.txt'); got=prep.find('FLAT_CMPL.zip')
    if f:h=open(f[0],encoding='latin-1',newline='\n')
    else:
        a=zipfile.ZipFile(got[0] if got else prep.fetch('https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip',TMP/'FLAT_CMPL.zip')); h=io.TextIOWrapper(a.open([x for x in a.namelist() if x.lower().endswith('.txt')][0]),encoding='latin-1',newline='\n')
    with h:
        for line in h:
            r=line.rstrip('\r\n').split('\t')
            if len(r)>=20:yield r[1].strip(),r[19]
SOURCES=dict(arxiv=(arxiv_all,lambda t:t),nhtsa=(nhtsa_all,mask))
def rebuild(u,rows,clean):
    """A few complaint numbers carry two different texts, so a document is the pair (id, text hash)."""
    want,got,other={}, {}, {}
    for k,h in zip(u['ids'],u['hashes']):want.setdefault(k,set()).add(h)
    for i,t in rows:
        k=key(i)[:32]
        if k in want:
            t=' '.join(clean(t).split()); h=digest(t).hex()
            if h in want[k]:got[k,h]=t
            elif t and t not in other.setdefault(k,[]):other[k].append(t)
    out,miss,changed=[],0,0
    for k,h in zip(u['ids'],u['hashes']):
        if (k,h) in got:out.append(got[k,h])
        elif other.get(k):out.append(other[k].pop(0)); changed+=1
        else:miss+=1
    return miss,changed,None if miss else out
def main(out):
    out=Path(out); (out/'corpora').mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True); log=[]
    for n in ORDER:
        src=ROOT/'corpora'/(n+'.json'); u=json.loads(src.read_text()); g=TMP/(n+'_texts.json')
        if g.exists() and [digest(x).hex() for x in json.loads(g.read_text())]==u['hashes']:miss,changed=0,0
        else:
            print('rebuilding',n,flush=True); f,clean=SOURCES[n]; miss,changed,t=rebuild(u,f(),clean)
            if miss or changed>REV*len(u['ids']):sys.exit(f'STOPPED: {n}: {miss} documents missing and {changed} revised, of {len(u["ids"])}. Nothing was scored. Send this output.')
            g.write_text(json.dumps(t))
        shutil.copy(src,out/'corpora'/(n+'.json')); log.append(dict(name=n,documents=len(u['ids']),missing=miss,revised=changed)); print(log[-1],flush=True)
    (out/'admission.json').write_text(json.dumps(dict(chosen=ORDER,log=log),indent=1))
if __name__=='__main__':main(sys.argv[1])
