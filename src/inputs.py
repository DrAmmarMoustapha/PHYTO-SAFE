"""Generate compact anonymous replay inputs and order-specific gain estimates."""
import numpy as np,pandas as pd
def increments(p,order):
 u=np.take_along_axis(p,order,axis=1)
 return u*np.cumprod(np.column_stack([np.ones(len(u)),1-u[:,:-1]]),axis=1)
def pack(name):
 stem='T21' if name=='Plant' else name
 f='work/'+stem;d=np.load('cache/'+name+'_replay.npz')
 a=pd.read_csv('cache/'+name+'_meta.csv');cal=pd.read_csv('audit/'+name+'_tuning.csv')
 y=d['y'];z=np.isfinite(y).all(1)
 if name=='Plant':z&=a.exact
 items=dict(fold=a.fold.values,group=a.cluster.values,large=a.large.values,exact=a.exact.values,new=a.novel.values,positive=(y==1).sum(1))
 for key in ['Pool','Hybrid','Tuned','MLP','ExactFixed3','RawPool','CatBoost','ET','LR','Prevalence','MarginalMix','Entropy']:
  o=d['order'][:,list(d['methods']).index(key),:].astype(int)
  items['y'+key]=np.take_along_axis(y,o,axis=1)
  if key in ['Pool','MLP','RawPool','CatBoost','ET','LR']:
   items['v'+key]=increments(d['prob'][:,list(d['models']).index(key),:].astype(float),o)
  if key=='Pool':
   items['members']=np.stack([increments(d['prob'][:,list(d['models']).index(k),:].astype(float),o) for k in ['LR','ET','CatBoost','MLP']],axis=1)
  if key in ['Tuned','Hybrid']:
   items['v'+key]=np.zeros(o.shape)
   for fold in a.fold.unique():
    ix=np.flatnonzero(a.fold==fold)
    D=np.load(f+('_plant' if name=='Plant' else '_outer')+str(fold)+'.npz')
    assert np.array_equal(a.row.values[ix],D['te'])
    v=np.load(f+'.npz')['Y'][D['nn'][len(D['ca']):]]
    w=(D['sim'][len(D['ca']):]+.01)**2;w/=w.sum(1,keepdims=True)
    loc=np.take_along_axis(v,o[ix,None,:],axis=2)
    first=loc*np.cumprod(np.concatenate([np.ones_like(loc[:,:,:1]),1-loc[:,:,:-1]],2),axis=2)
    beta=.5 if key=='Hybrid' else cal.chosen.iloc[fold]
    items['v'+key][ix]=(1-beta)*increments(D['p'][:,len(D['ca']):].mean(0),o[ix])+beta*(first*w[:,:,None]).sum(1)
 assert all(np.isfinite(u[z]).all() for u in items.values())
 np.savez_compressed('cache/'+name+'.npz',**{k:v[z] for k,v in items.items()})
 print(name,z.sum(),(items['positive'][z]>0).sum())
if __name__=='__main__':
 for name in ['T21','ATG','Plant','SID']:pack(name)
