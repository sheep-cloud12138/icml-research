from collections import Counter
import hashlib, json
import numpy as np
from experiments.open_world_poset.poset_data import enumerate_posets, TRUE, FALSE, UNKNOWN
from experiments.open_world_poset.e8 import build_partial_bank
bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=250,max_per_poset=400)
def g(t):
 raw=json.dumps([t.facts_pos,t.facts_neg],separators=(',',':')).encode(); return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')%5
val=[t for t in bank if g(t)==1]
for k,sel in {'true':[t for t in val if t.open_label==TRUE],'false':[t for t in val if t.open_label==FALSE],'uT':[t for t in val if t.open_label==UNKNOWN and t.closed_label==TRUE],'uF':[t for t in val if t.open_label==UNKNOWN and t.closed_label==FALSE]}.items(): print(k,len(sel))
