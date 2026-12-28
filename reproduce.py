"""Recompute the core, exploratory and S7 checks from saved predictions and per-draw scores."""
from pathlib import Path
import hashlib, os, sys, zipfile, json, subprocess, shutil, re, itertools
if not __debug__:
    raise RuntimeError("Run without -O. Assertions are part of this audit.")
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1")
import numpy as np
import pandas as pd
from scipy.stats import t
base=Path(__file__).resolve().parent
out=base/'build'
work=out/'replay'
source=work/'hierarchical-leaf-insertion'
logs=work/'logs'
tex=work/'tables'
figs=work/'figures'
for d in [tex,figs,logs]:
    d.mkdir(parents=True,exist_ok=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
archive=base/'evidence/Paper2_Reproduction.zip'
assert sha(archive)=='d85e3664c695972c18b89bea693f83c04c2eee7b9931600470abe1d1250acbd6'
# Restrict extraction to the trusted archive and reject unknown destinations.
with zipfile.ZipFile(archive) as z:
    for a in z.namelist():
        assert a.startswith(source.name+'/') and '..' not in a.split('/')
        assert (work/a).resolve().is_relative_to(work.resolve())
    z.extractall(work)
def manifest(path, omitted=()):
    missing=set()
    rows=path.read_text().splitlines()
    for row in rows:
        digest,name=row.split('  ',1)
        f=path.parent/name
        if not f.is_file():
            missing.add(name)
        else:
            assert sha(f)==digest,name
    assert missing==set(omitted),missing
    return dict(digest=sha(path),verified=len(rows)-len(missing),excluded=sorted(missing))
assert manifest(source/'SHA256SUMS')['verified']==1738
first=source/'1_confirmatory_test'
six=source/'6_exploratory_followup'
seven=source/'7_second_test'
s7=source/'5_learned_alternatives/simulated_insertion'
locks={}
for path,tag in [(first,'af1edc4c'),(six,'519faca7'),(seven,'6b2e12d5'),(s7,'6fe6179f')]:
    omit=['data/reference.npz','data/universe.json.gz'] if path==s7 else []
    info=manifest(path/'kit/LOCK.sha256',omit)
    assert info['digest'].startswith(tag)
    locks[path.name]=info
(work/'locks.json').write_text(json.dumps(locks,indent=2))
for f in (seven/'kit').rglob('*'):
    if f.is_file():
        assert sha(f)==sha(base/'locked'/f.relative_to(seven/'kit'))
with zipfile.ZipFile(base/'results/HTC_Final_Results.zip') as z:
    for name in z.namelist():
        if name.endswith('/'):continue
        ref=seven/('kit' if name in ['PLAN_FA.md','AMENDMENT_FA.md'] else 'results')/name
        assert z.read(name)==ref.read_bytes(),name
print("1,738 archived files verified. S7 includes 15 of 17 entries. See build/replay/locks.json.")
def run(label,script,*args):
    log=logs/(label+'.log')
    print(label,flush=True)
    with log.open('w',encoding='utf8') as file:
        code=subprocess.call([sys.executable,'-B',str(script),*map(str,args)],cwd=base,stdout=file,stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"See {log}\n{log.read_text(errors='replace')[-950:]}")
def compare(a,b):
    pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),check_exact=False,atol=1e-8,rtol=1e-8)
run('primary',base/'verify.py')
core=pd.read_csv(out/'audit.csv',dtype=str)
assert len(core)==648 and core.matches_precision.eq('1').all()
run('second_cases',source/'tools/recount_second_test.py',seven/'results')
for k in [1,2,3,5,10,15]:
    run(f'heldout_K{k}',source/'tools/recount_heldout.py',k)
for tag,path in [('first',first),('followup',six)]:
    dst=work/tag
    shutil.copytree(path/'results',dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('tables'))
    run(tag,path/'kit/summarize.py',dst)
    for name in ['means.csv','calibration.csv','contrasts.csv','scores.csv' if path==first else 'scores.csv.gz']:
        compare(dst/'tables'/name,path/'results/tables'/name)
assert json.loads((work/'first/tables/verdict.json').read_text())==json.loads((first/'results/tables/verdict.json').read_text())
run('S7',s7/'kit/summarize.py',s7/'results/study',work/'S7')
for name in ['scores','means','runs','decision','matched_rate','contrasts','contrasts_matched_rate']:
    compare(work/f'S7/{name}.csv',s7/f'results/{name}.csv')
verdict=json.loads((work/'S7/verdict.json').read_text())
assert verdict==json.loads((s7/'results/verdict.json').read_text()) and not verdict['go']
states=set()
for f in (s7/'results/study').glob('*.json'):
    rec=json.loads(f.read_text())
    key=rec['ds'],rec['split'],rec['arm'],rec['seed']
    assert key not in states
    states.add(key)
    if rec['arm']=='frozen':
        assert rec['seed']==0
    else:
        assert rec['seed'] in (1414,2718,5772) and rec['steps']==128 and rec['docs']==1536
assert len(states)==160
extra=[]
def printed(name,label):
    lines=(base/'verification/tables'/name).read_text().splitlines()
    line=next(x for x in lines if x.startswith(label+' &'))
    return iter(re.findall(r'[+-]?\d+\.\d+|[0-5](?=/5)',line))
def check(table,label,v,calculated):
    s=next(v)
    digits=len(s.split('.')[1]) if '.' in s else 0
    assert abs(float(s)-calculated)<.5*10**(-digits)+1e-9,(label,s,calculated)
    extra.append([table,label,s,float(calculated),1])
# Seed 0 hard predictions are checked in the follow-up's locked summarize.py.
# Scores from all three seeds supply the published comparison.
rows=[]
for f in sorted((six/'results/cases').glob('*_published_s*.json')):
    c,e,_,s=f.stem.split('_')
    for r in json.loads(f.read_text())['rows']:
        if r['mode']=='calibrated' and r['shots']==1 and r['arm'].startswith(('dfsl_s','cec_s')):
            rows.append([c,e,s,r['draw'],r['arm'],r['new']])
p=pd.DataFrame(rows,columns=['corpus','encoder','split','draw','arm','new'])
assert len(p)==1680 and not p.duplicated(subset=list(p.columns[:-1])).any()
for a in ['dfsl','cec']:
    v=printed('tab_pub4_j.tex',a.upper())
    part=p[p.arm.str.startswith(a)].copy()
    part['seed']=part.arm.str.extract('_s([0-2])').astype(int)
    part['step']=part.arm.str.endswith('+rank')
    assert part.groupby(['corpus','encoder','split','seed','step']).size().eq(7).all()
    z=part.groupby(['corpus','split','step']).new.mean().unstack()
    for c in ['arxiv','nhtsa']:
        b=z.loc[c,False]
        d=z.loc[c,True]-b
        for k,x in [('F1',b.mean()),('step',d.mean()),('wins',(d>1e-9).sum())]:
            check('8',f'{a} {c} {k}',v,x)
scores=pd.read_csv(work/'S7/scores.csv')
assert len(scores)==2240
g=scores.groupby(['ds','arm','split'])[['new','base','balanced']].mean()
arms=[('frozen','None (frozen)'),('supervised','Supervised'),('episodic','Symmetric episodes'),('insert_separate','Insertion, separate softmaxes'),('insert_joint','Insertion, joint (main)'),('insert_joint_notree','Insertion, joint, no hierarchy')]
for a,label in arms:
    v=printed('tab_S24.tex',label)
    for c in ('onet','cfpb18'):
        for field,x in g.loc[(c,a),:].mean().items():
            check('S24',f'{c} {a} {field}',v,x)
controls=[('frozen','Frozen'),('supervised','Supervised'),('episodic','Symmetric episodes'),('insert_separate','Separate softmaxes'),('insert_joint_notree','No hierarchy')]
for a,label in controls:
    v=printed('tab_S25.tex',label)
    for c in ('onet','cfpb18'):
        d=g.loc[(c,'insert_joint'),:].balanced-g.loc[(c,a),:].balanced
        assert len(d)==5
        width=t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(len(d))
        for k,x in [('delta',d.mean()),('lo',d.mean()-width),('hi',d.mean()+width)]:
            check('S25',f'{c} {a} {k}',v,x)
assert len(extra)==78
pd.concat([core,pd.DataFrame(extra,columns=core.columns)],ignore_index=True).to_csv(out/'audit_full.csv',index=False)
# Avoid the historical double rounding of 0.175192 to 0.175 then 0.17.
# Regenerate post-hoc endpoints from predictions and round only at typesetting.
lookup=core[core.table=='3'].set_index('item').recomputed_or_aggregated.astype(float)
ph=json.loads((seven/'posthoc/posthoc.json').read_text())
for c,contrast in itertools.product(['arxiv','nhtsa'],['rank-full','rank-proto']):
    ph[c]['boot'][contrast]=[lookup[f'{c} {contrast} {k}'] for k in ['difference','low','high']]
    assert lookup[f'{c} {contrast} difference']>0 and lookup[f'{c} {contrast} wins']>=4
(work/'posthoc_for_tables.json').write_text(json.dumps(ph,indent=2))
run('followup_tables',source/'paper/make_followup_tables.py',tex)
shutil.copyfile(tex/'tab_published.tex',tex/'tab_published_all.tex')
run('two_test_tables',source/'paper/make_second_test_tables.py',seven/'results',work/'posthoc_for_tables.json',tex)
run('short_labels',source/'paper/shorten_labels.py',tex,tex)
expected=json.loads((base/'verification/reference/table_inputs.json').read_text())
assert len(expected)==22
for name,h in expected.items():
    assert hashlib.sha256((tex/name).read_text().encode()).hexdigest()==h,name
run('primary_figures',source/'paper/make_figures.py',seven/'results',figs)
assert all((figs/f'fig_{n}.png').stat().st_size>0 for n in ['tests','components','routing'])
print('PASS. 726 entries, 22 TeX inputs and three main figures. See build/audit_full.csv.')
print('S7 continuation rule not met. Joint H1/H2 claim unconfirmed. H3 descriptive only.')
