import json, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN
tr,va,te=build_examples('prompt')
def xy(ex):
 x=np.stack([canonical_features(e) for e in ex]); y=np.array([e.label for e in ex]); return x,y
xa,ya=xy(tr); xb,yb=xy(va); xc,yc=xy(te)
for leaf in (15,31,63):
 clf=HistGradientBoostingClassifier(max_iter=500,learning_rate=0.05,max_leaf_nodes=leaf,l2_regularization=1.0,random_state=0).fit(xa,ya)
 p=clf.predict(xc); print(leaf, accuracy_score(yc,p), {int(k):float((p[yc==k]==k).mean()) for k in (0,1,2)})
