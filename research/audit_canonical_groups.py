import itertools, json, collections
import numpy as np
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets, TRUE, FALSE, UNKNOWN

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
for repeats,maxp in [(250,400),(1000,1000),(3000,3000)]:
    bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=repeats,max_per_poset=maxp)
    fg=collections.defaultdict(list); pg=collections.defaultdict(list)
    for t in bank: fg[canon_facts(t)].append(t); pg[canon_prompt(t)].append(t)
    print('r',repeats,'bank',len(bank),'fact groups',len(fg),'prompt groups',len(pg))
    for name,groups in [('fact',fg),('prompt',pg)]:
        labs=collections.Counter()
        for g in groups.values():
            labs.update(t.open_label for t in g)
        print(name,dict(labs),'group size',min(map(len,groups.values())),np.median(list(map(len,groups.values()))),max(map(len,groups.values())))
        # hash split groups 60/20/20 using sha
        import hashlib
        def bucket(k): return int.from_bytes(hashlib.blake2b(repr(k).encode(),digest_size=8).digest(),'little')%5
        tr=[k for k in groups if bucket(k)>=1]; va=[k for k in groups if bucket(k)==1]; te=[k for k in groups if bucket(k)==0]
        print(' split',len(tr),len(va),len(te),'test labels',dict(collections.Counter(t.open_label for k in te for t in groups[k])))
