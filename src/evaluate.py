"""Reconstruct choices made without test outcomes. Save a compact row-level replay file."""
import numpy as np,pandas as pd,os,sys
from scipy.special import comb
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from pathlib import Path
from itertools import combinations
def greedy(p,v,w,beta,allowed,k=6):
 # Columns are endpoints, v is the observed positive pattern of each neighbour
 r=np.arange(len(p));uncovered=w.copy();prob=np.ones(len(p));available=allowed.copy();order=[]
 for _ in range(k):
  gain=(1-beta)*p*prob[:,None]+beta*np.einsum('ij,ijk->ik',uncovered,v)
  a=np.where(available,gain,-np.inf).argmax(1)
  order.append(a);available[r,a]=False
  uncovered*=1-v[r,:,a];prob*=1-p[r,a]
 return np.stack(order,axis=1)
def fixed(y,allowed):
 # Cache the unpersonalised greedy solution by observed endpoint set
 patterns,inv=np.unique(allowed,axis=0,return_inverse=True)
 ids=[]
 for mask in patterns:
  r=y;L=[]
  for _ in range(6):
   j=int(np.argmax(np.where(mask,r.sum(0),-1)))
   L.append(j);mask[j]=False;r=r[r[:,j]==0]
  ids.append(L)
 return np.array(ids)[inv]
def top(p,allow):
 return np.argsort(-np.where(allow,p,-np.inf),kind='stable')[:,:6]
def make(name,mode='outer'):
 f='work/'+name;data=np.load(f+'.npz');y=data['Y'];a=pd.read_csv(f+'.csv')
 b=np.load(f+'_plant.npz') if name!='SID' else dict(broad=False,exact=False);a['broad']=b['broad'];a['exact']=b['exact']
 t=pd.read_csv('work/T21.csv');a['novel']=~a.id.isin(t.id);a['new_scaf']=~a.scaffold.isin(t.scaffold)
 scores=[];meta=[];yi=[];orders=[];audit=[];optimal=[];folds=[]
 for h in range(5 if mode=='outer' else 1):
  d=np.load(f+'_'+mode+str(h)+'.npz')
  tr,ca,te=d['tr'],d['ca'],d['te'];L=len(ca);s=slice(L,None)
  assert not set(d['nn'].ravel())-set(tr)
  if mode=='plant':assert not a.broad.iloc[np.r_[tr,ca]].any()
  for i,q in enumerate([tr,ca,te]):
   folds.append([name,mode,h,['fit','cal','test'][i],len(q),a.scaffold.iloc[q].nunique(),np.isfinite(y[q]).all(1).sum(),np.nansum(y[q])])
  v=y[d['nn']];assert np.isfinite(v).all()
  w=(d['sim']+.01)**2;w/=w.sum(1,keepdims=True)
  p=d['p'].mean(0);m=np.isfinite(y[np.r_[ca,te]])
  ref=y[tr][np.isfinite(y[tr]).all(1)]
  u=m[:L].all(1);grid=[0,.25,.5,.75,1];val=[]
  for beta in grid:
   ids=greedy(p[:L][u],v[:L][u],w[:L][u],beta,m[:L][u],3)
   val.append(int(np.any(np.take_along_axis(y[ca][u],ids,1)==1,axis=1).sum()))
  bt=grid[np.argmax(val)];audit.append([name,mode,h,u.sum(),*val,bt])
  p=p[s];v=v[s];w=w[s];m=m[s]
  q=dict(Prevalence=np.tile(d['pre'],(len(te),1)),LR=d['p'][0,s],ET=d['p'][1,s],CatBoost=d['p'][2,s],MLP=d['p'][3,s],Pool=p,RawPool=d['raw'][:,s].mean(0),Entropy=-abs(p-.5),MarginalMix=.5*(p+np.einsum('ij,ijk->ik',w,v)))
  for j,seed in enumerate([17,53,91]):q['Seed'+str(seed)]=d['seeds'][j,s]
  r={k:top(x,m) for k,x in q.items()}
  r['FixedCover']=fixed(ref,m)
  # Exact optimum for one fixed three-record set on complete training panels.
  # At other budgets and for incomplete records this column is not used.
  triples=combinations(range(y.shape[1]),3)
  best3=max(triples,key=lambda j:int(ref[:,j].max(axis=1).sum()))
  fixed3=r['FixedCover'].copy()
  fixed3[m.all(1)]=list(best3)+[j for j in range(y.shape[1]) if j not in best3][:3]
  r['ExactFixed3']=fixed3
  for key,beta in [('Local',1),('Hybrid',.5),('Tuned',bt)]:
   r[key]=greedy(p,v,w,beta,m)
  if name=='T21' and mode=='outer':
   # exhaustive audit only, no tuning or model selection on the test data
   mask=m.all(1);vv=v[mask];ww=w[mask];pp=p[mask];best=np.zeros(len(pp))
   def objective(idx):
    return .5*(1-np.prod(1-pp[:,idx],1))+.5*(ww*vv[:,:,idx].max(2)).sum(1)
   for idx in combinations(range(p.shape[1]),3):best=np.maximum(best,objective(list(idx)))
   z=r['Hybrid'][mask,:3];gc=np.take_along_axis(vv,z[:,None,:],2).max(2)
   actual=.5*(1-np.prod(1-np.take_along_axis(pp,z,1),1))+.5*(ww*gc).sum(1)
   assert np.all(actual>=(1-(2/3)**3)*best-1e-10)
   optimal.extend(zip(best,actual))
  meta.append(pd.DataFrame(dict(row=te,fold=h,cluster=pd.factorize(a.scaffold)[0][te],large=a.scaffold.isin(a.scaffold.value_counts().index[:2]).values[te],sim=d['sim'][s,0],**{k:a[k].values[te] for k in ['broad','exact','novel','new_scaf']})))
  scores.append(np.stack([x for k,x in q.items() if k!='Entropy'],1));yi.append(y[te]);orders.append(np.stack(list(r.values()),1))
 stem=name if mode=='outer' else 'Plant'
 if optimal:pd.DataFrame(optimal,columns=['opt','greedy']).to_csv('cache/exact_check.csv',index=False)
 pd.DataFrame(audit,columns=['panel','design','fold','n','w0','w25','w50','w75','w100','chosen']).to_csv('audit/'+stem+'_tuning.csv',index=False)
 pd.DataFrame(folds,columns=['panel','design','fold','split','n','groups','complete','positives']).to_csv('audit/'+stem+'_splits.csv',index=False)
 z=pd.concat(meta);assert z.row.is_unique
 if mode=='outer':assert len(z)==len(a)
 z.to_csv('cache/'+stem+'_meta.csv',index=False)
 np.savez_compressed('cache/'+stem+'_replay.npz',y=np.vstack(yi),tasks=data['tasks'],order=np.vstack(orders).astype('int8'),methods=list(r),prob=np.vstack(scores).astype('f'),models=[k for k in q if k!='Entropy'])
if __name__=='__main__':make(*sys.argv[1:])
