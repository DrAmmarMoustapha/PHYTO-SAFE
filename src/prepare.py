"""Reconcile recorded calls without filling in missing outcomes."""
import numpy as np,pandas as pd, json, os
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator,Descriptors as D, Lipinski as L
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.model_selection import GroupKFold
RDLogger.DisableLog('rdApp.*')
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
os.makedirs('work',exist_ok=True)
def build(name,path):
 d=pd.read_csv('data/'+path+'.csv.gz')
 tasks=list(d.columns[:12]) if name=='T21' else sorted(d.filter(regex='^ATG_.*_TRANS_up$').columns)
 if name=='SIDraw':tasks=[next(t for t in d if t.startswith(prefix)) for prefix in ['Hepatobiliary','Eye','Immune','Reproductive','Neoplasms','Endocrine','Blood','Congenital','Renal','Pregnancy','Ear','Cardiac']]
 if name=='CT':tasks=['CT_TOX']
 records={}; rejected=0; multi=0
 for i,s in enumerate(d.smiles):
  try:
   mol=Chem.MolFromSmiles(s)
   frags=[m for m in Chem.GetMolFrags(mol,asMols=True) if any(a.GetAtomicNum()==6 for a in m.GetAtoms())]
   m=max(frags,key=lambda m:(m.GetNumHeavyAtoms(),Chem.MolToSmiles(m)))
   if any(a.GetAtomicNum()==0 for a in m.GetAtoms()): raise ValueError()
   key=Chem.MolToInchiKey(m)
   if len(key)!=27: raise ValueError()
   multi+=int('.' in s)
   entry=records.setdefault(key[:14],(m,[],set()))
   entry[1].append(i);entry[2].add(key)
  except Exception:rejected+=1
 y=d[tasks].to_numpy(float)
 assert set(np.unique(y[np.isfinite(y)]))<={0.,1.}
 out=[];X=[];Y=[]; conflicts=0; absent=0
 for k,(m,idx,keys) in records.items():
  pos=np.any(y[idx]==1,axis=0);neg=np.any(y[idx]==0,axis=0)
  conflicts+=int(sum(pos&neg));row=np.where(pos^neg,pos.astype(float),np.nan)
  if np.isnan(row).all():absent+=1;continue
  Chem.RemoveStereochemistry(m)
  g=MurckoScaffoldSmiles(mol=m) or 'ACYCLIC'
  out.append([k,'|'.join(sorted(keys)),g,len(idx)])
  x=np.r_[gen.GetFingerprintAsNumPy(m),[func(m) for func in (D.MolWt,D.MolLogP,D.TPSA,L.NumHDonors,L.NumHAcceptors,L.NumRotatableBonds,L.RingCount,L.FractionCSP3)]]
  X.append(x);Y.append(row)
 a=pd.DataFrame(out,columns=['id','full','scaffold','rows']);Y=np.array(Y)
 for j,(_,te) in enumerate(GroupKFold(5).split(a,groups=a.scaffold)):a.loc[te,'fold']=j
 a['fold']=a.fold.astype(int)
 a.to_csv('work/'+name+'.csv',index=False)
 np.savez_compressed('work/'+name+'.npz',X=np.array(X,dtype='f'),Y=Y,tasks=tasks)
 info=dict(raw=len(d),rejected=rejected,multifragment=multi,unique=len(records),no_observation=absent,conflicts=conflicts,retained=len(a),observed=int(np.isfinite(Y).sum()),active=int(np.nansum(Y)),complete=int(np.isfinite(Y).all(1).sum()),scaffolds=a.scaffold.nunique(),largest=int(a.scaffold.value_counts().max()))
 print(name,info,flush=True)
 return a,info
if __name__=='__main__':
 t,i=build('T21','tox21');b,j=build('ATG','toxcast_data')
 json.dump(dict(T21=i,ATG=j,shared_id=int(b.id.isin(t.id).sum()),shared_scaffold_rows=int(b.scaffold.isin(t.scaffold).sum())),open('audit/cohorts.json','w'),indent=2)
