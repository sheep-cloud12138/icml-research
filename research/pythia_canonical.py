"""Pilot: canonicalized Pythia-70M on the open-world poset task."""
from __future__ import annotations
import argparse, copy, itertools, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset.e1e import split_query_bank
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.e10_pythia import balanced_accuracy, evaluate as eval_pythia, render
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import BOS, OPEN, FACT, QUERY, ARROW, NEG, EOS, SYM_OFFSET, Example, encode

ROOT=Path('.')
def text_for(t, perm=None):
    if perm is None:
        facts=[(a,b,False) for a,b in t.facts_pos]+[(a,b,True) for a,b in t.facts_neg]
        q=t.query
    else:
        facts=[(int(perm[a]),int(perm[b]),False) for a,b in t.facts_pos]+[(int(perm[a]),int(perm[b]),True) for a,b in t.facts_neg]
        q=(int(perm[t.query[0]]),int(perm[t.query[1]]))
    facts=sorted(facts,key=lambda x:(x[2],x[0],x[1]))
    pieces=['OPEN']
    for a,b,neg in facts: pieces.append(f"{chr(97+a)} {'!=' if neg else '->'} {chr(97+b)}")
    pieces.append(f"QUERY {chr(97+q[0])} -> {chr(97+q[1])}")
    return ' | '.join(pieces)

def canonical_text(t):
    return min(text_for(t,p) for p in itertools.permutations(range(t.n)))

def make_items(bank,rng,canonical,counts):
    pools={}
    for label in (TRUE,FALSE,UNKNOWN):
        if label==UNKNOWN:
            for closed in (TRUE,FALSE): pools[(label,closed)]=[t for t in bank if t.open_label==label and t.closed_label==closed]
        else: pools[(label,None)]=[t for t in bank if t.open_label==label]
    out=[]
    for key,n in counts.items():
        pool=pools[key]; idx=rng.choice(len(pool),size=n,replace=len(pool)<n)
        for i in idx:
            t=pool[int(i)]; out.append((canonical_text(t) if canonical else text_for(t), t.open_label))
    return out

def batches(items,tok,bs,device,shuffle=False,rng=None):
    order=np.arange(len(items))
    if shuffle: rng.shuffle(order)
    for st in range(0,len(order),bs):
        chosen=[items[int(i)] for i in order[st:st+bs]]
        enc=tok([x for x,_ in chosen],padding=True,truncation=True,max_length=128,return_tensors='pt')
        yield {k:v.to(device) for k,v in enc.items()}, torch.tensor([y for _,y in chosen],device=device)

def train(seed,args,train_items,val_items,tok,device):
    torch.manual_seed(seed); np.random.seed(seed)
    backbone=AutoModel.from_pretrained(ROOT/'models/pythia-70m',local_files_only=True,torch_dtype=torch.float32).to(device)
    head=nn.Linear(backbone.config.hidden_size,3).to(device)
    opt=torch.optim.AdamW(list(backbone.parameters())+list(head.parameters()),lr=args.lr,weight_decay=args.weight_decay)
    rng=np.random.default_rng(seed+100); best=None; stale=0
    for ep in range(args.epochs):
        backbone.train(); head.train(); losses=[]
        for enc,y in batches(train_items,tok,args.batch_size,device,True,rng):
            out=backbone(input_ids=enc['input_ids'],attention_mask=enc['attention_mask']); last=out.last_hidden_state
            lengths=enc['attention_mask'].sum(1)-1; pooled=last[torch.arange(last.shape[0],device=device),lengths]
            logits=head(pooled); loss=F.cross_entropy(logits,y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(backbone.parameters())+list(head.parameters()),1.0); opt.step(); losses.append(float(loss.detach()))
        vr=eval_pythia(backbone,head,val_items,tok,args.batch_size,device); bal=balanced_accuracy(vr['pred'],vr['label'])
        print(json.dumps({'seed':seed,'epoch':ep,'loss':float(np.mean(losses)),'val_bal':bal}),flush=True)
        if best is None or bal>best[0]: best=(bal,copy.deepcopy(backbone.state_dict()),copy.deepcopy(head.state_dict())); stale=0
        else:
            stale+=1
            if stale>=args.patience: break
    backbone.load_state_dict(best[1]); head.load_state_dict(best[2]); return backbone,head,float(best[0])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--epochs',type=int,default=4); ap.add_argument('--patience',type=int,default=2); ap.add_argument('--batch-size',type=int,default=32); ap.add_argument('--lr',type=float,default=2e-5); ap.add_argument('--weight-decay',type=float,default=0.01); ap.add_argument('--train-per-label',type=int,default=1000); args=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=130,max_per_poset=400); trb,vab,teb=split_prompt_bank(bank)
    n=args.train_per_label; counts={(TRUE,None):n,(FALSE,None):n,(UNKNOWN,TRUE):n//2,(UNKNOWN,FALSE):n//2}
    val_counts={(TRUE,None):60,(FALSE,None):240,(UNKNOWN,TRUE):240,(UNKNOWN,FALSE):300}
    test_counts={(TRUE,None):80,(FALSE,None):500,(UNKNOWN,TRUE):350,(UNKNOWN,FALSE):350}
    train_items=make_items(trb,np.random.default_rng(9300),True,counts); val_items=make_items(vab,np.random.default_rng(9301),True,val_counts); test_items=make_items(teb,np.random.default_rng(9302),True,test_counts)
    tok=AutoTokenizer.from_pretrained(ROOT/'models/pythia-70m',local_files_only=True); tok.pad_token=tok.eos_token
    out=[]
    for seed in args.seeds:
        st=time.perf_counter(); backbone,head,bal=train(seed,args,train_items,val_items,tok,device); result=eval_pythia(backbone,head,test_items,tok,args.batch_size,device)
        row={'seed':seed,'val_bal':bal,'test':{k:float((result['pred'][result['label']==v]==v).mean()) for k,v in (('true',TRUE),('false',FALSE),('unknown',UNKNOWN))},'elapsed':time.perf_counter()-st}
        out.append(row); print(json.dumps(row,indent=2))
    Path('research/results/pythia_canonical.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print({k:float(np.mean([r['test'][k] for r in out])) for k in ('true','false','unknown')})
if __name__=='__main__': main()
