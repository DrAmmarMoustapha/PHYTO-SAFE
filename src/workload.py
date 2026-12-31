"""Accounting only. Augment initial checks by inspecting remaining entries of flagged cases."""
import pandas as pd
rows=[]
for n,m in [('T21',12),('Plant',12),('ATG',26),('SID',12)]:
 a=pd.read_csv('results/'+n+'_decisions.csv')
 s=pd.read_csv('results/'+n+'_summary.csv')
 for k in ['Protected','Pool','Hybrid','Tuned','MLP','ExactFixed3']:
  r=s[(s.method==k)&(s.subset=='all')].iloc[0]
  z=int(((m-a.allocated)*a.hit).sum()) if k=='Protected' else int((m-3)*r.caught)
  rows.append([n,k,r.entries,z,r.entries+z,m*r.n,r.caught,r.missed])
pd.DataFrame(rows,columns='panel policy initial extra total full_review caught missed'.split()).to_csv('results/workload.csv',index=False)
