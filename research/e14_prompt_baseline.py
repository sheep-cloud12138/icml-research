import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from experiments.open_world_poset import e14_uniform_generator as e14
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE, UNKNOWN
tr,va,te=e14.build_examples(0)
def get(items):
 sel=[x for x in items if int(x.open_label)==UNKNOWN]
 X=np.stack([canonical_features(x) for x in sel]); y=np.array([int(x.closed_label)==TRUE for x in sel]).astype(int); return X,y
Xtr,ytr=get(tr); Xva,yva=get(va); Xte,yte=get(te)
print(len(ytr),len(yva),len(yte),ytr.mean(),yte.mean())
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1.,random_state=0).fit(Xtr,ytr)
print('val',roc_auc_score(yva,m.predict_proba(Xva)[:,1]),'test',roc_auc_score(yte,m.predict_proba(Xte)[:,1]))
