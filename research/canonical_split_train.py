"""Train/evaluate on canonical-group splits with no permutation leakage."""
from __future__ import annotations
import argparse, copy, hashlib, itertools, json, time, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

from experiments.open_world_poset.e1 import collate, evaluate, summarize_eval
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import encode
from experiments.open_world_poset.tiny_model import TinyTransformer

def canon_facts(t):
    best=None
    for p in itertools.permutations(range(t.n)):
        key=tuple(sorted([(int(p[a]),int(p[b]),0) for a,b in t.facts_pos]+[(int(p[a]),int(p[b]),1) for a,b in t.facts_neg]))
        if best is None or key<best: best=key
    return best

def canon_prompt(t):
    best=None
    for p in itertools.permutations(range(t.n)):
        facts=tuple(sorted([(int(p[a]),int(p[b]),0) for a,b in t.facts_pos]+[(int(p[a]),int(p[b]),1) for a,b in t.facts_neg]))
        key=(facts,(int(p[t.query[0]]),int(p[t.query[1]])))
        if best is None or key<best: best=key
    return best

def bucket(key):
    return int.from_bytes(hashlib.blake2b(repr(key).encode(),digest_size=8).digest(),'little')%5

def split_groups(bank,kind):
    fn=canon_facts if kind=='facts' else canon_prompt
    groups=collections.defaultdict(list)
    for t in bank: groups[fn(t)].append(t)
    tr=[];va=[];te=[]
    for k,items in groups.items():
        b=bucket(k)
        if b==0: te.extend(items)
        elif b==1: va.extend(items)
        else: tr.extend(items)
    return tr,va,te,groups

def make_examples(templates,rng,canonical=False):
    if canonical:
        # use lexicographically smallest token sequence
        out=[]
        for t in templates:
            best=None
            for p in itertools.permutations(range(t.n)):
                facts=[(int(p[a]),int(p[b]),0) for a,b in t.facts_pos]+[(int(p[a]),int(p[b]),1) for a,b in t.facts_neg]
                facts=sorted(facts,key=lambda x:(x[2],x[0],x[1]))
                from experiments.open_world_poset.seq_data import BOS,OPEN,FACT,ARROW,NEG,QUERY,EOS,SYM_OFFSET,Example
                toks=[BOS,OPEN]
                for a,b,neg in facts: toks.extend((FACT,SYM_OFFSET+a,NEG if neg else ARROW,SYM_OFFSET+b))
                toks.extend((QUERY,SYM_OFFSET+int(p[t.query[0]]),ARROW,SYM_OFFSET+int(p[t.query[1]]),EOS))
                toks=tuple(toks)
                if best is None or toks<best: best=toks
            out.append(Example(tokens=best,label=t.open_label,mode=0,open_label=t.open_label,closed_label=t.closed_label,posterior_true=t.posterior_true,iso_class=t.iso_class,template_id=id(t),n=t.n,false_kind=t.false_kind))
        return out
    return [encode(t,0,rng) for t in templates]

def train_tiny(seed,args,train,val,device):
    torch.manual_seed(seed);np.random.seed(seed)
    m=TinyTransformer(vocab_size=16,width=128,layers=6,heads=4,ff_width=512,dropout=0.05).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    rng=np.random.default_rng(seed+100);best=None;stale=0
    for ep in range(args.epochs):
        m.train();order=rng.permutation(len(train));losses=[]
        for st in range(0,len(order),128):
            b=[train[int(i)] for i in order[st:st+128]];tok,mask,lab=collate(b,device);loss=F.cross_entropy(m(tok,mask),lab)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();losses.append(float(loss.detach()))
        sch.step();rv=evaluate(m,val,device);bal=np.mean([(rv['pred'][(rv['mode']==0)&(rv['label']==k)]==k).mean() for k in (0,1,2)])
        print(json.dumps({'seed':seed,'epoch':ep,'loss':float(np.mean(losses)),'val_bal':float(bal)}),flush=True)
        if best is None or bal>best[0]:best=(bal,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=args.patience:break
    m.load_state_dict(best[1]);return m,float(best[0])

def evaluate_classes(templates,pred):
    lab=np.array([t.open_label for t in templates]); vals={}
    for name,k in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN)):
        vals[name]=float((pred[lab==k]==k).mean()) if (lab==k).any() else float('nan')
    vals['balanced']=float(np.nanmean(list(vals.values())))
    vals['n']=len(lab)
    vals['counts']={name:int((lab==k).sum()) for name,k in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN))}
    return vals

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['prompt','facts'],default='prompt');ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--epochs',type=int,default=15);ap.add_argument('--patience',type=int,default=3);ap.add_argument('--canonical',action='store_true');args=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=250,max_per_poset=400)
    tr,va,te,groups=split_groups(bank,args.kind)
    print('split sizes',len(tr),len(va),len(te),'groups',len(groups),flush=True)
    rng=np.random.default_rng(8100);train=make_examples(tr,rng,args.canonical);val=make_examples(va,rng,args.canonical);test=make_examples(te,rng,args.canonical)
    # GBM on canonical features
    def xy(ex): return np.stack([canonical_features(e) for e in ex]),np.array([e.label for e in ex])
    xa,ya=xy(train);xc,yc=xy(test)
    gbm=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=0).fit(xa,ya);gp=gbm.predict(xc)
    rows=[]
    for seed in args.seeds:
        st=time.perf_counter();m,bal=train_tiny(seed,args,train,val,device);r=evaluate(m,test,device);row={'seed':seed,'val_bal':bal,'test':summarize_eval(r),'test_classes':evaluate_classes(te,r['pred']),'elapsed':time.perf_counter()-st};rows.append(row);print(json.dumps(row,indent=2))
    out={'args':vars(args),'split_sizes':{'train':len(tr),'val':len(va),'test':len(te)},'gbm':{'accuracy':float(accuracy_score(yc,gp)),'classes':evaluate_classes(te,gp)},'seeds':rows}
    Path(f'research/results/canonical_split_{args.kind}_{"canon" if args.canonical else "random"}.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('gbm',json.dumps(out['gbm'],indent=2))
if __name__=='__main__':main()
