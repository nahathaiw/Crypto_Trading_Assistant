import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss
from xgboost import XGBClassifier
from trading.ml.features import dataset,load_history,build_features,make_labels,split_mask
from predict import predict_frame
x,y,c=dataset('train')
v,z,k=dataset('val')
hist=load_history()
print('Test July 1 to Dec 20 2026 UTC. Training and validation use project split. Seed 0.')
def fit(a,b,d,e):
 m=XGBClassifier(n_estimators=1000,learning_rate=.03,max_depth=4,min_child_weight=50,subsample=.7,colsample_bytree=.7,early_stopping_rounds=40,eval_metric="mlogloss",n_jobs=4,random_state=0)
 return m.fit(a,b,eval_set=[(d,e)],verbose=False)
shared=fit(x.assign(is_eth=(c=='ETH').astype(int)),y,v.assign(is_eth=(k=='ETH').astype(int)),z)
for coin,bars in hist.items():
 f=build_features(bars,hist['BTC'],hist['ETH'])
 t=make_labels(bars)
 rows=np.flatnonzero(split_mask(f.index,'test') & t.notna())
 p=predict_frame(f,rows)
 p['average']=np.mean(list(p.values()),axis=0)
 p['XGB+coin']=shared.predict_proba(f.iloc[rows].assign(is_eth=int(coin=='ETH')))
 p['separateXGB']=fit(x[c==coin],y[c==coin],v[k==coin],z[k==coin]).predict_proba(f.iloc[rows])
 ok=np.isfinite(np.hstack(list(p.values()))).all(1)
 actual=t.iloc[rows[ok]].values
 print(coin,len(actual),'sideways',round((actual==1).mean(),4),'accuracy balanced logloss')
 for name,a in p.items():
  q=a[ok].astype(float);q/=q.sum(1,keepdims=True)
  print(name,*(round(r,5) for r in [(q.argmax(1)==actual).mean(),balanced_accuracy_score(actual,q.argmax(1)),log_loss(actual,q)]))
