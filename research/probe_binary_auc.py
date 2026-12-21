import json, numpy as np, torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
D=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def load(p,s):
 m=TinyTransformer(vocab_size=16,width=128,layers=6,heads=4,ff_width=512,dropout=0.05).to(D); m.load_state_dict(torch.load(p/f'model_seed{s}.pt',map_location=D)); m.eval(); return m
tr,va,te=build_examples('prompt')
for name,p in [('standard',Path('research/results/e17_standard5_pat8')),('balanced',Path('research/results/e17_uniform5_pat8'))]:
 vals=[]
 for s in range(5):
  m=load(p,s); a=evaluate(m,tr,D,True); b=evaluate(m,va,D,True); c=evaluate(m,te,D,True)
  # binary: UNKNOWN vs FALSE only
  def xy(r):
   mask=(r['open_label']==UNKNOWN)|(r['label']==FALSE)
   return r['pooled_hidden'][mask], (r['label'][mask]==UNKNOWN).astype(int)
  xa,ya=xy(a); xb,yb=xy(b); xc,yc=xy(c)
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000,class_weight='balanced')).fit(xa,ya)
  sc=clf.predict_proba(xc)[:,1]
  vals.append({'auc_unknown_vs_false':float(roc_auc_score(yc,sc)),'auc_unknown_vs_true':float(roc_auc_score((c['label']==UNKNOWN).astype(int)[(c['open_label']==UNKNOWN)|(c['label']==TRUE)],clf.predict_proba(c['pooled_hidden'][(c['open_label']==UNKNOWN)|(c['label']==TRUE)])[:,1]))})
 print(name,vals)
