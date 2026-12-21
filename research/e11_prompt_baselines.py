import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from experiments.open_world_poset import e8_analysis
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE

train,val,test=e8_analysis.build_examples('prompt')
def data(result):
    mask=result.open_label==2
    X=np.stack([canonical_features(x) for i,x in enumerate(result.examples) if mask[i]])
    y=(result.closed_label[mask]==TRUE).astype(int)
    return X,y
# build_examples returns Example lists; wrap
class R:
    def __init__(self,items): self.examples=items; self.open_label=np.array([int(x.open_label) for x in items]); self.closed_label=np.array([int(x.closed_label) for x in items])
tr,va,te=R(train),R(val),R(test)
Xtr,ytr=data(tr); Xva,yva=data(va); Xte,yte=data(te)
print(Xtr.shape,Xva.shape,Xte.shape, ytr.mean(), yva.mean(), yte.mean())
models={
 'logistic': make_pipeline(StandardScaler(), LogisticRegression(C=1.0,max_iter=3000,class_weight='balanced')),
 'rf': RandomForestClassifier(n_estimators=500,min_samples_leaf=10,max_features='sqrt',class_weight='balanced_subsample',n_jobs=-1,random_state=0),
 'hgb': HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0),
 'mlp': make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,64),alpha=1e-3,max_iter=1000,early_stopping=True,random_state=0)),
}
for name,m in models.items():
    m.fit(Xtr,ytr)
    pv=m.predict_proba(Xva)[:,1]; pt=m.predict_proba(Xte)[:,1]
    print(name,'val',roc_auc_score(yva,pv),'test',roc_auc_score(yte,pt))
