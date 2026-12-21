from collections import defaultdict, Counter
import hashlib, json
import numpy as np
from experiments.open_world_poset.poset_data import enumerate_posets, TRUE, FALSE, UNKNOWN
from experiments.open_world_poset.e8 import build_partial_bank

bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
def prompt_key(t):
    raw=json.dumps([t.facts_pos,t.facts_neg],separators=(',',':')).encode()
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')%5
splits={i:[] for i in range(5)}
for t in bank: splits[prompt_key(t)].append(t)
for i in range(5):
    s=splits[i]
    print('group',i,'templates',len(s),'prompts',len({(t.facts_pos,t.facts_neg) for t in s}),'labels',dict(Counter(t.open_label for t in s)),'unknown_closed',dict(Counter(t.closed_label for t in s if t.open_label==UNKNOWN)))
tr=[]; va=[]; te=[]
for g,s in splits.items():
  (te if g==0 else va if g==1 else tr).extend(s)
print('train prompts',len({(t.facts_pos,t.facts_neg) for t in tr}),'val',len({(t.facts_pos,t.facts_neg) for t in va}),'test',len({(t.facts_pos,t.facts_neg) for t in te}))
print('overlap test-train prompts',len({(t.facts_pos,t.facts_neg) for t in te}&{(t.facts_pos,t.facts_neg) for t in tr}))
# query units
for n,s in [('train',tr),('val',va),('test',te)]:
 print(n,'query units',len({(t.facts_pos,t.facts_neg,t.query) for t in s}))
# pools test
for key, selected in {
 'true':[t for t in te if t.open_label==TRUE],
 'false':[t for t in te if t.open_label==FALSE],
 'uT':[t for t in te if t.open_label==UNKNOWN and t.closed_label==TRUE],
 'uF':[t for t in te if t.open_label==UNKNOWN and t.closed_label==FALSE],
}.items(): print('test pool',key,len(selected))
# train pools
for key, selected in {
 'true':[t for t in tr if t.open_label==TRUE],
 'false':[t for t in tr if t.open_label==FALSE],
 'uT':[t for t in tr if t.open_label==UNKNOWN and t.closed_label==TRUE],
 'uF':[t for t in tr if t.open_label==UNKNOWN and t.closed_label==FALSE],
}.items(): print('train pool',key,len(selected))
# iso classes
print('test iso',sorted({t.iso_class for t in te}), 'train iso', sorted({t.iso_class for t in tr}))
