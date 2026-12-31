"""Outer scaffold evaluation, disjoint calibration, masked multitask network."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd, torch,sys
from scipy.special import expit,logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier
from rdkit import DataStructs as DS
from rdkit.Chem import rdFingerprintGenerator
import time
torch.set_num_threads(1)
def network(x,y,seed):
 torch.manual_seed(seed)
 net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],128),torch.nn.ReLU(),torch.nn.Dropout(.3),torch.nn.Linear(128,y.shape[1]))
 opt=torch.optim.AdamW(net.parameters(),lr=.002)
 x=torch.Tensor(x);y=torch.Tensor(y);seen=y.isfinite()
 for ep in range(18):
  for b in torch.randperm(len(y)).split(128):
   o=net(x[b]);m=seen[b];loss=torch.nn.functional.binary_cross_entropy_with_logits(o[m],y[b][m])
   opt.zero_grad();loss.backward();opt.step()
 net.eval()
 with torch.no_grad():return net(x[len(y):]).sigmoid().numpy()
def platt(p,y,pre):
 a=np.isfinite(y);X=logit(p.clip(1e-5,1-1e-5))[:,None]
 if np.unique(y[a]).size<2:return np.repeat(pre,len(X))
 return LogisticRegression(C=1).fit(X[:len(a)][a],y[a]).predict_proba(X)[:,1]
def run(name,mode='outer'):
 d=np.load('work/'+name+'.npz');x=d['X'].copy();y=d['Y'];a=pd.read_csv('work/'+name+'.csv')
 fps=[DS.CreateFromBitString(''.join(np.where(r,'1','0'))) for r in x[:,:1024]]
 if mode=='plant':
  sel=np.load('work/'+name+'_plant.npz')['broad'];test=np.where(sel)[0]
  other=np.where(~a.scaffold.isin(a.scaffold[sel]))[0]
  ii,jj=next(GroupKFold(4).split(other,groups=a.scaffold.iloc[other]))
  folds=[(other[ii],other[jj],test)]
 else:
  folds=[(np.where(~a.fold.isin([f,(f+1)%5]))[0],np.where(a.fold==(f+1)%5)[0],np.where(a.fold==f)[0]) for f in range(5)]
 for fold,(tr,ca,te) in enumerate(folds):
  start=time.time()
  assert all(set(a.scaffold.iloc[r]).isdisjoint(a.scaffold.iloc[s]) for r,s in [(tr,ca),(tr,te),(ca,te)])
  print(name,mode,fold,len(tr),len(ca),len(te),flush=True)
  ix=np.r_[tr,ca,te];h=np.r_[ca,te];X=x[ix].copy()
  X[:,-8:]=StandardScaler().fit(X[:len(tr),-8:]).transform(X[:,-8:]).clip(-8,8)
  z=X[len(tr):];pre=(np.nansum(y[tr],0)+1)/(np.isfinite(y[tr]).sum(0)+2)
  seeds=np.array([network(X,y[tr],s) for s in (17,53,91)])
  raw=np.zeros((4,len(h),y.shape[1]));raw[3]=seeds.mean(0)
  for j in range(y.shape[1]):
   mask=np.isfinite(y[tr,j]);target=y[tr,j][mask].astype(int)
   models=[LogisticRegression(C=.1,max_iter=500),ExtraTreesClassifier(n_estimators=100,min_samples_leaf=2,random_state=17,n_jobs=2),CatBoostClassifier(iterations=100,depth=5,learning_rate=.1,verbose=False,allow_writing_files=False,random_seed=17,thread_count=2)]
   for l,mod in enumerate(models):
    if np.unique(target).size<2:raw[l,:,j]=pre[j];continue
    mod.fit(X[:len(tr)][mask],target);raw[l,:,j]=mod.predict_proba(z)[:,1]
  p=raw.copy()
  for j in range(y.shape[1]):
   for l in range(4):p[l,:,j]=platt(raw[l,:,j],y[ca,j],pre[j])
  ref=tr[np.isfinite(y[tr]).all(1)]
  lookup=[fps[i] for i in ref];nn=[];sim=[]
  for i in h:
   v=np.array(DS.BulkTanimotoSimilarity(fps[i],lookup))
   top=np.argsort(-v,kind='stable')[:50];nn.append(ref[top]);sim.append(v[top])
  np.savez_compressed(f'work/{name}_{mode}{fold}.npz',tr=tr,ca=ca,te=te,pre=pre,p=p,raw=raw,seeds=seeds,nn=nn,sim=sim)
  print('seconds',round(time.time()-start,1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
