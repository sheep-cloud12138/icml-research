import numpy as np, time
from experiments.open_world_poset.poset_data import enumerate_posets
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
for maxp,reps in [(1000,600),(2000,1000)]:
 t=time.time(); b=build_partial_bank(enumerate_posets(4),np.random.default_rng(8100),repeats=reps,max_per_poset=maxp)
 tr,va,te=split_prompt_bank(b)
 print(maxp,reps,'templates',len(b),'prompts',len({(x.facts_pos,x.facts_neg) for x in b}),'split prompts',len({(x.facts_pos,x.facts_neg) for x in tr}),len({(x.facts_pos,x.facts_neg) for x in va}),len({(x.facts_pos,x.facts_neg) for x in te}),'sec',round(time.time()-t,1))
