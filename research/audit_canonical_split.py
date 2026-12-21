import itertools, json, numpy as np
from pathlib import Path
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.poset_data import enumerate_posets

def canon(t):
    best=None
    for p in itertools.permutations(range(t.n)):
        facts=sorted([(int(p[a]),int(p[b]),0) for a,b in t.facts_pos]+[(int(p[a]),int(p[b]),1) for a,b in t.facts_neg])
        q=(int(p[t.query[0]]),int(p[t.query[1]]))
        key=(tuple(facts),q)
        if best is None or key<best: best=key
    return best
bank=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=250,max_per_poset=400)
tr,va,te=split_prompt_bank(bank)
ctr={canon(t) for t in tr}; cva={canon(t) for t in va}; cte={canon(t) for t in te}
print(len(bank),len(tr),len(va),len(te))
print('canonical overlap train-test',len(ctr&cte),'train-val',len(ctr&cva),'val-test',len(cva&cte))
print('test templates whose canon in train',sum(canon(t) in ctr for t in te),'/',len(te))
print('test canon unique',len(cte),'train canon unique',len(ctr))
# exact fact set (without query) canonical overlap
def fact_canon(t):
    best=None
    for p in itertools.permutations(range(t.n)):
        key=(tuple(sorted((int(p[a]),int(p[b]),0) for a,b in t.facts_pos)+sorted((int(p[a]),int(p[b]),1) for a,b in t.facts_neg)))
        if best is None or key<best: best=key
    return best
ftr={fact_canon(t) for t in tr}; fte={fact_canon(t) for t in te}
print('fact canonical overlap train-test',len(ftr&fte),'test facts in train',sum(fact_canon(t) in ftr for t in te),'/',len(te))
Path('research/results/canonical_split_audit.json').write_text(json.dumps({'n':len(bank),'train':len(tr),'val':len(va),'test':len(te),'canonical_overlap_train_test':len(ctr&cte),'test_canon_in_train':sum(canon(t) in ctr for t in te),'test_canon_unique':len(cte),'train_canon_unique':len(ctr),'fact_canonical_overlap_train_test':len(ftr&fte),'test_fact_canon_in_train':sum(fact_canon(t) in ftr for t in te)},indent=2),encoding='utf-8')
