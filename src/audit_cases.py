"""Derive summary counts after local analysis, without publishing case records."""
import numpy as np
import pandas as pd
rows=[]; pairs=[]
for tag in ['T21','ATG','Plant','SID']:
 d=np.load('cache/'+tag+'.npz')
 k=pd.read_csv('results/'+tag+'_decisions.csv').allocated.values
 y=d['yPool'];r=y[:,:3].max(1);H=(y*(np.arange(6)<k[:,None])).max(1)
 B=(k==2)&(y[:,:2].max(1)==0)&(y[:,2]==1);C=(k>3)&(r==0)
 assert np.array_equal(B,H<r) and np.all(C[H>r])
 P=(d['positive']>0).sum();D=(k==2).sum();R=(k>3).sum()
 M=min(C.sum(),P-r.sum());assert -D<=-B.sum()<=H.sum()-r.sum()<=M-B.sum()<=R
 rows.append([tag,len(y),len(np.unique(d['group'])),P,r.sum(),D,R,B.sum(),C.sum(),-B.sum(),M-B.sum(),(H>r).sum(),H.sum()])
 x=pd.read_csv('results/'+tag+'_effects.csv')
 x['active']=P;x['both']=H.sum()-x.wins;x['neither']=P-x.both-x.wins-x.losses
 x['disagree']=x.wins+x.losses;x['discordance']=x.disagree/P;x['net']=x.wins-x.losses
 assert (x.neither>=0).all() and np.allclose(x.net,x['diff']*P)
 pairs.append(x)
pd.DataFrame(rows,columns='panel n scaffolds active H0 D R L unflagged_extensions post_lower post_upper gains H'.split()).astype({v:int for v in 'n scaffolds active H0 D R L unflagged_extensions post_lower post_upper gains H'.split()}).to_csv('results/bounds.csv',index=False)
pd.concat(pairs).to_csv('results/paired_audit.csv',index=False)
