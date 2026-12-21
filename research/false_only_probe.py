"""Pilot: false-only probe abstention (UNKNOWN vs FALSE probe)."""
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
from research.paired_eval import paired_test_examples

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def load(p,s):
 m=TinyTransformer(vocab_size=16,width=128,layers=6,heads=4,ff_width=512,dropout=0.05).to(device); m.load_state_dict(torch.load(p/f'model_seed{s}.pt',map_location=device)); m.eval(); return m

def fit(train_result, val_result):
 x=train_result['pooled_hidden']; y=(train_result['label']==UNKNOWN).astype(int)
 # only unknown and false examples
 mask=(train_result['open_label']==UNKNOWN)|(train_result['label']==FALSE)
 x=x[mask]; y=y[mask]
 best=None
 for C in (0.001,0.01,0.1,1.0,10.0):
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000,class_weight='balanced')).fit(x,y)
  xv=val_result['pooled_hidden']; yv=(val_result['label']==UNKNOWN).astype(int)
  mv=(val_result['open_label']==UNKNOWN)|(val_result['label']==FALSE)
  auc=roc_auc_score(yv[mv],clf.predict_proba(xv[mv])[:,1])
  if best is None or auc>best[0]: best=(auc,C,clf)
 return best

def apply(result,score,tau):
 pred=result['pred'].copy()
 sel=pred==FALSE
 pred[sel & (score>=tau)]=UNKNOWN
 vals={}
 for name,lab in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN)):
  m=(result['mode']==0)&(result['label']==lab); vals[name]=float((pred[m]==lab).mean())
 vals['balanced']=float(np.mean(list(vals.values())))
 wrong=(result['mode']==0)&(result['label']==UNKNOWN)&(pred!=UNKNOWN)
 vals['unknown_error_false_share']=float((pred[wrong]==FALSE).mean()) if wrong.any() else float('nan')
 vals['abstain_false_rate']=float((pred[result['mode']==0][result['label']==FALSE]==UNKNOWN).mean())
 return vals

train,val,test=build_examples('prompt'); paired=paired_test_examples(); out={}
for name,path in [('standard',Path('research/results/e17_standard5_pat8')),('balanced',Path('research/results/e17_uniform5_pat8'))]:
 rows=[]
 for seed in range(5):
  m=load(path,seed); tr=evaluate(m,train,device,True); va=evaluate(m,val,device,True); te=evaluate(m,test,device,True); pe=evaluate(m,paired,device,True)
  auc,C,clf=fit(tr,va)
  sv=clf.predict_proba(va['pooled_hidden'])[:,1]; st=clf.predict_proba(te['pooled_hidden'])[:,1]; sp=clf.predict_proba(pe['pooled_hidden'])[:,1]
  best=None
  for tau in np.linspace(0,1,101):
   rv=apply(va,sv,tau)
   # maximize balanced accuracy, with forced-true/false at least 90% if possible
   key=(rv['balanced'], rv['false'], rv['true'])
   if best is None or key>best[0]: best=(key,float(tau),rv,apply(te,st,tau),apply(pe,sp,tau))
  row={'seed':seed,'auc':float(auc),'C':C,'tau':best[1],'val':best[2],'test':best[3],'paired':best[4],'baseline_test':apply(te,st,2.0),'baseline_paired':apply(pe,sp,2.0)}
  rows.append(row); print(name,seed,json.dumps(row,indent=2))
 out[name]=rows
Path('research/results/false_only_probe.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print({k:{m:float(np.nanmean([r['test'][m] for r in v])) for m in ('true','false','unknown','balanced')} for k,v in out.items()})
