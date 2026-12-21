"""Pilot: lexicographic canonicalization wrapper for open-world posets."""
from __future__ import annotations
import argparse, copy, itertools, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from experiments.open_world_poset.e1 import collate, evaluate, summarize_eval
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import BOS, OPEN, FACT, QUERY, ARROW, NEG, EOS, SYM_OFFSET, Example, encode
from experiments.open_world_poset.tiny_model import TinyTransformer

def toks_for(t, perm):
    facts=[(int(perm[a]),int(perm[b]),False) for a,b in t.facts_pos]+[(int(perm[a]),int(perm[b]),True) for a,b in t.facts_neg]
    facts=tuple(sorted(facts,key=lambda x:(x[2],x[0],x[1])))
    toks=[BOS,OPEN]
    for a,b,neg in facts: toks.extend((FACT,SYM_OFFSET+a,NEG if neg else ARROW,SYM_OFFSET+b))
    toks.extend((QUERY,SYM_OFFSET+int(perm[t.query[0]]),ARROW,SYM_OFFSET+int(perm[t.query[1]]),EOS))
    return tuple(toks)

def canonical_example(t):
    best=min(toks_for(t,p) for p in itertools.permutations(range(t.n)))
    return Example(tokens=best,label=t.open_label,mode=0,open_label=t.open_label,closed_label=t.closed_label,posterior_true=t.posterior_true,iso_class=t.iso_class,template_id=id(t),n=t.n,false_kind=t.false_kind)

def make_examples(bank,rng,canonical,counts):
    pools={}
    for label in (TRUE,FALSE,UNKNOWN):
        if label==UNKNOWN:
            for closed in (TRUE,FALSE): pools[(label,closed)]=[t for t in bank if t.open_label==label and t.closed_label==closed]
        else: pools[(label,None)]=[t for t in bank if t.open_label==label]
    out=[]
    for key,n in counts.items():
        pool=pools[key]; idx=rng.choice(len(pool),size=n,replace=len(pool)<n)
        for i in idx: out.append(canonical_example(pool[int(i)]) if canonical else encode(pool[int(i)],0,rng))
    return out

def train(seed,train_examples,val_examples,device,epochs=20,patience=4):
    torch.manual_seed(seed); np.random.seed(seed)
    m=TinyTransformer(vocab_size=16,width=128,layers=6,heads=4,ff_width=512,dropout=0.05).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0.01); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    rng=np.random.default_rng(seed+100); best=None; stale=0
    for ep in range(epochs):
        m.train(); order=rng.permutation(len(train_examples))
        for st in range(0,len(order),128):
            b=[train_examples[int(i)] for i in order[st:st+128]]; tok,mask,lab=collate(b,device); loss=F.cross_entropy(m(tok,mask),lab)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        sch.step(); rv=evaluate(m,val_examples,device); bal=np.mean([(rv['pred'][(rv['mode']==0)&(rv['label']==k)]==k).mean() for k in (0,1,2)])
        if best is None or bal>best[0]: best=(bal,copy.deepcopy(m.state_dict())); stale=0
        else:
            stale+=1
            if stale>=patience: break
    m.load_state_dict(best[1]); return m,float(best[0])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); args=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=250,max_per_poset=400); trb,vab,teb=split_prompt_bank(bank)
    counts={(TRUE,None):2000,(FALSE,None):2000,(UNKNOWN,TRUE):1000,(UNKNOWN,FALSE):1000}
    val_counts={(TRUE,None):60,(FALSE,None):300,(UNKNOWN,TRUE):240,(UNKNOWN,FALSE):300}
    test_counts={(TRUE,None):80,(FALSE,None):500,(UNKNOWN,TRUE):350,(UNKNOWN,FALSE):350}
    train_c=make_examples(trb,np.random.default_rng(8200),True,counts); val_c=make_examples(vab,np.random.default_rng(8201),True,val_counts)
    test_c=make_examples(teb,np.random.default_rng(8202),True,test_counts); test_r=make_examples(teb,np.random.default_rng(8203),False,test_counts)
    out={}
    for mode,train_examples in (('random',make_examples(trb,np.random.default_rng(8300),False,counts)),('canonical',train_c)):
        rows=[]
        for seed in args.seeds:
            m,bal=train(seed,train_examples,val_c,device)
            rows.append({'seed':seed,'val_bal':bal,'canonical_test':summarize_eval(evaluate(m,test_c,device)),'random_test':summarize_eval(evaluate(m,test_r,device))})
            print(mode,json.dumps(rows[-1],indent=2))
        out[mode]=rows
    Path('research/results/canonical_wrapper.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print({k:{t:float(np.mean([r[t]['open_unknown_acc'] for r in v])) for t in ('canonical_test','random_test')} for k,v in out.items()})
if __name__=='__main__': main()
