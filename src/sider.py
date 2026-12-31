import pandas as pd,numpy as np,json
from sklearn.model_selection import GroupKFold
from prepare import build
a,info=build('SIDraw','sider')
d=np.load('work/SIDraw.npz')
exclude=set(pd.read_csv('work/T21.csv').id)|set(pd.read_csv('work/ATG.csv').id)
mask=~a.id.isin(exclude)
info['overlap_removed']=int(sum(~mask))
a=a[mask].copy().reset_index(drop=True)
for j,(_,te) in enumerate(GroupKFold(5).split(a,groups=a.scaffold)):a.loc[te,'fold']=j
a.to_csv('work/SID.csv',index=False)
np.savez_compressed('work/SID.npz',X=d['X'][mask],Y=d['Y'][mask],tasks=d['tasks'])
info['retained_after_overlap']=len(a)
info['tasks']=list(d['tasks'])
info['complete_after_overlap']=int(np.isfinite(d['Y'][mask]).all(1).sum())
print(info);json.dump(info,open('audit/SID.json','w'),indent=2)
