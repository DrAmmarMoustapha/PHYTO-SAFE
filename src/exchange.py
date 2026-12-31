"""Bounded exchanges under a shared review budget. No outcomes enter plan()."""
import numpy as np
def envelope(v,member=None,rho=0):
 cost=v[:,2].copy()
 gain=v[:,3:6].copy()
 if rho:
  cost=(1-rho)*cost+rho*np.maximum(cost,member[:,:,2].max(1))
  gain=(1-rho)*gain+rho*np.minimum(gain,member[:,:,3:6].min(1))
 # minorise the increments of each fixed prefix
 gain=np.minimum.accumulate(gain,axis=1)
 assert np.all(cost>=gain[:,0]-1e-7)
 return cost,gain
def plan(cost,gain,cap):
 n=len(cost);k=np.full(n,3,dtype=int);r=int(n*cap)
 D=np.argsort(cost,kind='stable')[:r];R=np.argsort(-gain.ravel(),kind='stable')[:r]
 take=gain.ravel()[R]>cost[D]+1e-12
 D=D[take];R=R[take]
 assert not np.intersect1d(D,R//3).size
 k[D]-=1;np.add.at(k,R//3,1)
 assert k.sum()==3*n and k.min()>=2 and k.max()<=6 and len(D)<=r
 val=(gain.ravel()[R]-cost[D]).sum()
 return k,val
def allocation(fold,cost,gain,cap):
 k=np.zeros(len(fold),int);cert=0
 for h in np.unique(fold):
  ix=fold==h;k[ix],u=plan(cost[ix],gain[ix],cap);cert+=u
 return k,cert
def replay_boot(fold,cost,gain,cap,y,inv,weights):
 # Resample whole scaffold groups. Duplicating cases preserves sorted score
 # order. Within a group of identical copies, any tie gives the same total.
 first=np.argmax(np.c_[y,np.ones(len(y))],axis=1)
 hits=np.zeros(len(weights),int)
 for f in np.unique(fold):
  ix=np.flatnonzero(fold==f)
  d=ix[np.argsort(cost[ix],kind='stable')]
  r=np.argsort(-gain[ix].ravel(),kind='stable')
  rid=ix[r//3];g=gain[ix].ravel()[r]
  c=cost[d];loss=first[d]==2;win=first[rid]==(3+r%3)
  for start in range(0,len(weights),80):
   w=weights[start:start+80]
   lim=np.floor(w[:,inv[ix]].sum(1)*cap).astype(int)
   if not lim.max():continue
   def choose(idx):
    # First lim positions after repetition, accounting for multiplicities
    reps=w[:,inv[idx]]
    cs=np.cumsum(reps,axis=1,dtype='i')
    freq=np.minimum(reps,np.maximum(0,(lim[:,None]-cs+reps)))
    return np.repeat(np.tile(np.arange(len(idx)),len(w)),freq.ravel())
   dd=choose(d);rr=choose(rid)
   good=g[rr]>c[dd]+1e-12
   diff=(win[rr].astype(int)-loss[dd])*good
   hits[start:start+len(w)]+=np.diff(np.r_[0,np.cumsum(diff)][np.r_[0,np.cumsum(lim)]])
 return hits
