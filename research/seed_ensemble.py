"""Pilot: seed ensemble over frozen checkpoints."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from experiments.open_world_poset.e1 import evaluate, summarize_eval
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.paired_eval import paired_test_examples, summarize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def load(path, seed):
    m=TinyTransformer(vocab_size=16,width=128,layers=6,heads=4,ff_width=512,dropout=0.05).to(device)
    m.load_state_dict(torch.load(path/f'model_seed{seed}.pt',map_location=device)); m.eval(); return m

train,val,test=build_examples('prompt'); paired=paired_test_examples(); out={}
for name,path in [('standard',Path('research/results/e17_standard5_pat8')),('balanced',Path('research/results/e17_uniform5_pat8'))]:
    models=[load(path,s) for s in range(5)]
    results=[]
    for examples in (test,paired):
        probs=[]; labels=[]; closed=[]; modes=[]
        for m in models:
            r=evaluate(m,examples,device); probs.append(r['prob'])
        p=np.mean(probs,axis=0); pred=p.argmax(axis=1)
        r0=evaluate(models[0],examples,device)
        labels=r0['label']; closed=r0['closed_label']; modes=r0['mode']
        results.append(summarize(pred,labels,closed) if modes[0]==0 else None)
    # use custom for standard with summarize_eval
    r0=evaluate(models[0],test,device); probs=np.mean([evaluate(m,test,device)['prob'] for m in models],axis=0); pred=probs.argmax(axis=1)
    def met(pred,res):
        out={}
        for n,l in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN)):
            sel=res['mode']==0; sel &= res['label']==l; out[n]=float((pred[sel]==l).mean())
        out['balanced']=float(np.mean(list(out.values())))
        return out
    out[name]={'test':met(pred,r0),'paired':summarize(pred if False else np.mean([evaluate(m,paired,device)['prob'] for m in models],axis=0).argmax(axis=1),r0['label'] if False else evaluate(models[0],paired,device)['open_label'],evaluate(models[0],paired,device)['closed_label'])}
print(json.dumps(out,indent=2))
Path('research/results/seed_ensemble.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
