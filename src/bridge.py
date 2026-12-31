"""Secondary frozen transfer stress test. Aggregate evaluation only."""
from train import *
from prepare import build
import json
a,info=build('CT','clintox')
ref=pd.concat([pd.read_csv('work/'+n+'.csv') for n in ('T21','ATG','SIDraw')])
mask=~a.id.isin(ref.id);new=~a.scaffold.isin(ref.scaffold)
data=np.load('work/CT.npz');xct=data['X'][mask].copy()
yt=data['Y'][mask,0];assert np.isfinite(yt).all()
info['external_n']=len(yt);info['new_scaffold']=int(new[mask].sum())
json.dump(info,open('audit/CT.json','w'),indent=2)
a=a[mask].copy();a['new']=new[mask]
data=np.load('work/T21.npz');x=data['X'];y=data['Y']
pred=[];errs=[]
for fold in range(5):
 d=np.load('work/T21_outer%d.npz'%fold)
 tr,ca,te=d['tr'],d['ca'],d['te'];ix=np.r_[tr,ca,te]
 X=np.vstack([x[ix],xct])
 X[:,-8:]=StandardScaler().fit(X[:len(tr),-8:]).transform(X[:,-8:]).clip(-8,8)
 z=X[len(tr):];pre=d['pre']
 raw=np.zeros((4,len(z),y.shape[1]))
 raw[3]=np.mean([network(X,y[tr],seed) for seed in [17,53,91]],0)
 for j in range(y.shape[1]):
  obs=np.isfinite(y[tr,j]);target=y[tr,j][obs].astype(int)
  models=[LogisticRegression(C=.1,max_iter=500),ExtraTreesClassifier(n_estimators=100,min_samples_leaf=2,random_state=17,n_jobs=2),CatBoostClassifier(iterations=100,depth=5,learning_rate=.1,verbose=False,allow_writing_files=False,random_seed=17,thread_count=2)]
  for i,mod in enumerate(models):
   if len(np.unique(target))<2:raw[i,:,j]=pre[j];continue
   mod.fit(X[:len(tr)][obs],target);raw[i,:,j]=mod.predict_proba(z)[:,1]
  for i in range(4):raw[i,:,j]=platt(raw[i,:,j],y[ca,j],pre[j])
 err=float(abs(raw[:,:len(z)-len(yt)]-d['p']).max());errs.append(err)
 print(fold,err,flush=True)
 pred.append(raw[:,-len(yt):].mean(0))
p=np.mean(pred,0);score=1-np.prod(1-np.sort(p)[:,-3:],1)
pd.DataFrame(dict(cluster=pd.factorize(a.scaffold)[0],novel=a.new.values,outcome=yt,proxy=score,weight=xct[:,-8])).to_csv('cache/bridge.csv',index=False)
json.dump(errs,open('audit/refit_errors.json','w'))
