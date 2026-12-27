"""Frozen sentence encoders. python encode.py OUT"""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np, torch
from config import *
from prep import TMP
def main(out):
    from transformers import AutoModel,AutoTokenizer
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    for name in json.loads((Path(out)/'admission.json').read_text())['chosen']:
        texts=json.loads((TMP/(name+'_texts.json')).read_text()); sha=hashlib.sha256(json.dumps(texts).encode()).hexdigest()
        for enc,(model,rev,h,pool) in ENCODERS.items():
            f=TMP/f'emb_{name}_{enc}.npz'
            if f.exists() and str(np.load(f)['texts'])==sha:continue
            if os.environ.get('HTC_TEST_MODEL'):d=Path(os.environ['HTC_TEST_MODEL'])
            else:
                from huggingface_hub import snapshot_download
                d=Path(snapshot_download(model,revision=rev,allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors']))
                assert hashlib.sha256((d/'model.safetensors').read_bytes()).hexdigest()==h,'Unexpected weights: '+model
            tok=AutoTokenizer.from_pretrained(d)(texts,truncation=True,max_length=MAXLEN,padding='max_length',return_tensors='pt'); m=AutoModel.from_pretrained(d,add_pooling_layer=False).float().to(dev).eval()
            n=tok['attention_mask'].sum(1).numpy(); o=np.argsort(n,kind='stable'); E=None; t=time.time()
            with torch.inference_mode():
                for a in range(0,len(o),128):
                    j=o[a:a+128]; x={k:v[j,:int(n[j].max())].to(dev) for k,v in tok.items()}; z=m(**x).last_hidden_state.float(); w=x['attention_mask'][:,:,None].float()
                    v=z[:,0] if pool=='cls' else (z*w).sum(1)/w.sum(1); v=torch.nn.functional.normalize(v,dim=-1).cpu().numpy()
                    if E is None:E=np.empty((len(o),v.shape[1]),'f2')
                    E[j]=v
            assert np.isfinite(E).all() and abs(np.linalg.norm(E.astype('f4'),axis=1)-1).max()<.002
            np.savez(f,emb=E,texts=np.array(sha)); print(name,enc,E.shape,'truncated',int((n==MAXLEN).sum()),round(time.time()-t,1),'s',flush=True)
if __name__=='__main__':main(sys.argv[1])
