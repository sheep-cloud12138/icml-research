"""Pilot: continuous probe-guided logit reweighting for abstention."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.paired_eval import paired_test_examples, summarize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load(path, seed):
    m = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    m.load_state_dict(torch.load(path / f'model_seed{seed}.pt', map_location=device)); m.eval(); return m

def fit_probe(tr, va):
    x = tr['pooled_hidden']; y = (tr['open_label'] == UNKNOWN).astype(int)
    xv = va['pooled_hidden']; yv = (va['open_label'] == UNKNOWN).astype(int)
    best = None
    for C in (0.001,0.01,0.1,1.0,10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced')).fit(x,y)
        s = clf.predict_proba(xv)[:,1]
        auc = roc_auc_score(yv,s)
        if best is None or auc > best[0]: best=(auc,C,clf)
    return best

def apply(result, score, alpha):
    logits = np.log(np.clip(result['prob'],1e-9,1.0))
    logits[:,UNKNOWN] += alpha * score
    pred = logits.argmax(axis=1)
    vals={}
    for name,lab in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN)):
        sel=(result['mode']==0)&(result['label']==lab); vals[name]=float((pred[sel]==lab).mean())
    vals['balanced']=float(np.mean(list(vals.values())))
    wrong=(result['mode']==0)&(result['label']==UNKNOWN)&(pred!=UNKNOWN)
    vals['unknown_error_false_share']=float((pred[wrong]==FALSE).mean()) if wrong.any() else float('nan')
    return vals

train,val,test=build_examples('prompt'); paired=paired_test_examples(); out={}
for name,path in [('standard',Path('research/results/e17_standard5_pat8')),('balanced',Path('research/results/e17_uniform5_pat8'))]:
    rows=[]
    for seed in range(5):
        m=load(path,seed); tr=evaluate(m,train,device,collect_hidden=True); va=evaluate(m,val,device,collect_hidden=True); te=evaluate(m,test,device,collect_hidden=True); pe=evaluate(m,paired,device,collect_hidden=True)
        auc,C,clf=fit_probe(tr,va)
        sv=clf.predict_proba(va['pooled_hidden'])[:,1]; st=clf.predict_proba(te['pooled_hidden'])[:,1]; sp=clf.predict_proba(pe['pooled_hidden'])[:,1]
        best=None
        for alpha in np.linspace(-10,10,81):
            rv=apply(va,sv,alpha); key=(rv['balanced'], -rv['unknown_error_false_share'])
            if best is None or key>best[0]: best=(key,float(alpha),rv,apply(te,st,alpha),apply(pe,sp,alpha))
        row={'seed':seed,'probe_auc':float(auc),'alpha':best[1],'val':best[2],'test':best[3],'paired':best[4],'baseline_test':apply(te,st,0),'baseline_paired':apply(pe,sp,0)}
        rows.append(row); print(name,seed,json.dumps(row,indent=2))
    out[name]=rows
Path('research/results/probe_logit_reweight.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({k:{m:float(np.nanmean([r[m] for r in v])) for m in ('probe_auc','alpha')} for k,v in out.items()},indent=2))
