"""Small exact optimisation and independent allocation replay checks."""
from exchange import *
from itertools import product
from scipy.stats import norm
import pandas as pd
def main():
 rng=np.random.default_rng(42)
 for j in range(150):
  n=5;v=np.sort(rng.random((n,6)),1)[:,::-1];M=rng.random((n,4,6));r=rng.random()
  c,g=envelope(v,M,r);cap=float(rng.choice([.2,.4,.6,1]))
  k,val=plan(c,g,cap)
  def obj(x):return sum(-c[i] if t==2 else g[i,:t-3].sum() for i,t in enumerate(x))
  best=max(obj(x) for x in product(range(2,7),repeat=n) if sum(x)==3*n and x.count(2)<=int(cap*n))
  assert abs(val-best)<1e-10 and abs(obj(k)-best)<1e-10
 print('150 exhaustive five-case allocations verified')
 for name in ['T21','ATG','Plant','SID']:
  data=dict(np.load('cache/'+name+'.npz'));fold=data['fold'];y=data['yPool']
  C,G=envelope(data['vPool'],data['members'],.25)
  _,ix=np.unique(data['group'],return_inverse=True);ng=ix.max()+1
  W=rng.multinomial(ng,np.repeat(1/ng,ng),size=30)
  boot=replay_boot(fold,C,G,.15,y,ix,W)
  for b,w in enumerate(W):
   indices=np.repeat(np.arange(len(y)),w[ix])
   k,cert=allocation(fold[indices],C[indices],G[indices],.15)
   h=np.array([max(y[i,:t]) for i,t in zip(indices,k)])
   assert boot[b]==h.sum()-y[indices,:3].max(1).sum()
  a=pd.read_csv('results/'+name+'_summary.csv');a=a[a.subset=='all']
  for row in a.itertuples():
   assert row.entries==3*len(y)
   if row.method=='Protected' or row.method.endswith('Flex'):continue
   assert int(data['y'+row.method][:,:3].max(1).sum())==row.caught
  assert (a.gains<=a.receivers).all() and (a.losses<=a.donors).all()
  e=pd.read_csv('results/'+name+'_effects.csv')
  assert (e.holm>=e.p-1e-12).all() and (e.valid==4999).all()
  assert (e.wins-e.losses==a.caught.iloc[0]-a.caught.values[1:]).all()
  print(name,'30 explicit resample/reallocation checks and all denominators passed')
 effect=pd.read_csv('results/T21_effects.csv').set_index('comparator').loc['MLPFlex']
 q=(effect.wins+effect.losses)/621
 rows=[]
 for delta in [.01,.02,.03,.05]:
  for alpha in [.05,.05/20]:
   for de in [1,1.5,2]:
    n=int(np.ceil(de*(norm.ppf(1-alpha/2)*np.sqrt(q)+norm.ppf(.80)*np.sqrt(q-delta**2))**2/delta**2))
    rows.append([delta,alpha,de,q,n,int(np.ceil(n*2889/621))])
 pd.DataFrame(rows,columns='delta alpha design_effect discordance active_required total_if_same_prevalence'.split()).to_csv('results/power_scenarios.csv',index=False)
 print('PASS')
if __name__=='__main__':main()
