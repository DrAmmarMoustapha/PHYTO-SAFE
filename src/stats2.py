import os
for m in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[m]='1'
from exchange import *
import pandas as pd,sys
def adjust(p):
 o=p.argsort();r=p.copy();r[o]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]));return r
def study(name):
 data=dict(np.load('cache/'+name+'.npz'));rng=np.random.default_rng(20261231)
 main=[];tests=[];sensitivity=[];rows=[];dist=[]
 samples={'all':np.ones_like(data['positive'],bool),'minus2':~data['large']}
 if name=='ATG':samples['unique']=data['new']
 for subset,sel in samples.items():
  d={k:v[sel] for k,v in data.items()};fold=d['fold'];n=len(fold);positive=d['positive']>0;P=positive.sum()
  g,inv=np.unique(d['group'],return_inverse=True)
  mat=np.ones((1,len(g)),dtype=np.int16)
  if subset=='all':
   mat=np.vstack([mat,rng.multinomial(len(g),np.full(len(g),1/len(g)),size=4999).astype('int16')])
  den=mat@np.bincount(inv,weights=positive)
  def score(key,cap=0,rho=0,infer=False,label=''):
   y=d['y'+key];ref=y[:,:3].max(1);k=np.full(n,3);diff=0;cert=0
   if cap:
    cost,gain=envelope(d['v'+key],d['members'],rho)
    k,cert=allocation(fold,cost,gain,cap)
    if infer:diff=replay_boot(fold,cost,gain,cap,y,inv,mat)
   picks=y*(np.arange(6)<k[:,None]);H=picks.max(1);C=H.sum()
   out=[name,subset,label,n,P,int(C),C/P,int(P-C),(P-C)/(n-C) if n>C else np.nan,picks.sum()/d['positive'].sum(),int(sum(k==2)),int(sum(k>3)),int(sum(H>ref)),int(sum(H<ref)),cert,int(k.sum()),int(sum((d['positive']==1)&(H==0)))]
   if infer:
    draw=(mat@np.bincount(inv,weights=ref,minlength=len(g))+diff)/np.where(den>0,den,np.nan)
    assert abs(draw[0]-C/P)<1e-10
    return out,draw,H,k
   return out
  policies=[('Protected','Pool',.15,.25)]+[(s,s,0,0) for s in ['Pool','Hybrid','Tuned','MLP','ExactFixed3','RawPool','CatBoost','ET','LR','Prevalence','MarginalMix','Entropy']]+[(s+'Flex',s,.15,0) for s in ['Pool','RawPool','MLP','Hybrid','Tuned','CatBoost','ET','LR']]
  tmp=[]; deviations=[]
  for label,key,cap,rho in policies:
   out,draw,H,k=score(key,cap,rho,True,label);main.append(out)
   if label=='Protected':
    base=draw;u=H
    if subset=='all':
     cases=pd.DataFrame(dict(fold=fold,cluster=d['group'],positive=positive.astype(int),allocated=k,hit=H.astype(int)))
     cases.to_csv('results/'+name+'_decisions.csv',index=False)
    for f in np.unique(fold):
     ix=(fold==f);dist.append([name,subset,f,int(ix.sum()),int(sum(positive[ix])),int(sum(H[ix])),int(k[ix].sum()),*np.bincount(k[ix],minlength=7)[2:7]])
   elif subset=='all':
    delta=base-draw;est=delta[0];b=delta[1:];b=b[np.isfinite(b)]
    lo,hi=np.percentile(b,[2.5,97.5])
    p=(1+sum(abs(b-est)>=abs(est)-1e-12))/(len(b)+1)
    deviations.append(delta-est)
    tmp.append([name,label,est,lo,hi,p,int(sum(u>H)),int(sum(u<H)),len(b)])
  if tmp:
   radius=np.nanquantile(np.nanmax(np.abs(np.stack(deviations)[:,1:]),0),.95)
   for row,q in zip(tmp,adjust(np.array([r[5] for r in tmp]))):tests.append(row+[q,row[2]-radius,row[2]+radius])
  for rho in [0,.25,.5,.75,1]:
   for cap in [0,.05,.10,.15,.25,.5,1.]:
    sensitivity.append(score('Pool',cap,rho)+[rho,cap])
 def dump(tag,arr,cols):
  pd.DataFrame(arr,columns=cols.split()).to_csv('results/'+name+'_'+tag+'.csv',index=False)
 cols='panel subset method n positive caught coverage missed residual signal_recall donors receivers gains losses model_bound entries missed_single'
 dump('summary',main,cols);dump('effects',tests,'panel comparator diff low high p wins losses valid holm simultaneous_low simultaneous_high')
 dump('grid',sensitivity,cols+' rho cap')
 dump('folds',dist,'panel subset fold n positive caught entries k2 k3 k4 k5 k6')
 print(name,main[0],flush=True)
if __name__=='__main__':study(sys.argv[1])
