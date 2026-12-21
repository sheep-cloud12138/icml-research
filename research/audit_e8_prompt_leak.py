from collections import defaultdict, Counter
import numpy as np
from experiments.open_world_poset.poset_data import enumerate_posets
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.e1e import split_query_bank, query_group

posets = enumerate_posets(4)
bank = build_partial_bank(posets, np.random.default_rng(8100), repeats=250, max_per_poset=400)
tr, va, te = split_query_bank(bank, 4)
print('templates', len(bank), len(tr), len(va), len(te))
def pkey(t): return (t.facts_pos, t.facts_neg)
def hidkey(t): return (t.facts_pos, t.facts_neg, t.query)
for name, split in [('train',tr),('val',va),('test',te)]:
    print(name, 'templates',len(split),'prompts',len({pkey(t) for t in split}),'queryunits',len({(t.facts_pos,t.facts_neg,t.query) for t in split}), 'iso',len({t.iso_key for t in split}))
trp={pkey(t) for t in tr}; vap={pkey(t) for t in va}; tep={pkey(t) for t in te}
print('test prompts seen train',len(tep&trp), '/',len(tep), 'seen val',len(tep&vap), 'seen trainval',len(tep&(trp|vap)))
# fraction test templates whose exact (pos,neg) facts occur train
seen=sum(pkey(t) in trp for t in te); print('test templates exact prompt in train',seen,'/',len(te))
# hidden poset identification: same facts appear with how many distinct true labels?
byfacts=defaultdict(set)
for t in bank: byfacts[pkey(t)].add(int(t.closed_label))
print('fact sets',len(byfacts),'both hidden true/false',sum(len(v)>1 for v in byfacts.values()),'single',sum(len(v)==1 for v in byfacts.values()))
# query leakage: test query unit same facts_pos/query in train (ignoring neg)
def qk(t): return (t.facts_pos,t.query)
trq={qk(t) for t in tr}; teq={qk(t) for t in te}
print('test query units seen train same pos/query',len(teq&trq),'/',len(teq))
# test hidden labels by prompt overlap
for label,name in [(0,'true'),(1,'false')]:
  sub=[t for t in te if t.closed_label==label]
  print(name, len(sub), 'overlap',sum(pkey(t) in trp for t in sub)/len(sub))
# unique positive facts / negative patterns
print('unique facts_pos',len({t.facts_pos for t in bank}),'unique fact pairs',len({pkey(t) for t in bank}))
# exact prompt seen in train with same hidden label? closed label constant per prompt?
pol=defaultdict(set)
for t in bank: pol[pkey(t)].add(int(t.closed_label))
print('label ambiguity within prompt', sum(len(v)>1 for v in pol.values()))
# same prompt in train and test opposite labels counts
for name,split in [('train',tr),('test',te)]:
  c=Counter((pkey(t),int(t.closed_label)) for t in split)
  print(name,'distinct prompt-label pairs',len(c))
# Count same prompt both labels across split
opp=0; same=0
trl=defaultdict(set); tel=defaultdict(set)
for t in tr: trl[pkey(t)].add(int(t.closed_label))
for t in te: tel[pkey(t)].add(int(t.closed_label))
for p in set(trl)&set(tel):
  if trl[p]==tel[p]: same+=1
  else: opp+=1
print('shared prompt same label',same,'opposite label',opp)
