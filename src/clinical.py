"""Frozen out-of-source association, uncertainty by scaffold, no clinical threshold."""
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
a=pd.read_csv('cache/bridge.csv')
out=[];rng=np.random.default_rng(20261231)
def stats(y,score):
 gt=(score[y==1,None]>score[y==0]).mean();ties=(score[y==1,None]==score[y==0]).mean()
 order=np.argsort(-score);val=score[order];Y=y[order]
 end=np.flatnonzero(np.r_[np.diff(val)!=0,True]);S=Y.cumsum()[end]
 return gt+.5*ties,((S/(end+1))*np.diff(np.r_[0,S])).sum()/S[-1]
for subset,b in [('all',a),('new_scaffolds',a[a.novel])]:
 g,ix=np.unique(b.cluster,return_inverse=True)
 y=b.outcome.values;X=b[['proxy','weight']].values
 def estimate(sel):
  u,v=[stats(y[sel],s[sel]) for s in X.T]
  return [*u,*v,u[0]-v[0]]
 obs=estimate(np.arange(len(y)))
 assert abs(obs[0]-roc_auc_score(y,X[:,0]))<1e-10
 assert abs(obs[1]-average_precision_score(y,X[:,0]))<1e-10
 boot=[]
 for w in rng.multinomial(len(g),np.full(len(g),1/len(g)),size=4999):
  j=np.repeat(np.arange(len(b)),w[ix])
  if len(np.unique(y[j]))==2:boot.append(estimate(j))
 for key,o,s in zip(['proxy_auc','proxy_ap','mass_auc','mass_ap','paired_auc_difference'],obs,np.array(boot).T):
  out.append([subset,len(y),int(y.sum()),len(g),key,o,*np.percentile(s,[2.5,97.5]),len(s)])
p=pd.DataFrame(out,columns='subset n positive groups metric estimate lo hi valid'.split())
p.to_csv('results/clinical.csv',index=False);print(p.round(4).to_string(index=False))
