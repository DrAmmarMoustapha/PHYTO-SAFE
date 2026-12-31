import pandas as pd,numpy as np,re,json
from pathlib import Path
assert Path('data/Ingredients_All.txt').stat().st_size==25238280
plants=set(pd.read_csv('data/Plants.txt',sep='\t',encoding='latin1',quoting=3).Plant_ID)
assoc=pd.read_csv('data/Plant_Ingredient_Associations_allIngredients.txt',sep='\t',header=None,names=['plant','item'])
ing=pd.read_csv('data/Ingredients_All.txt',sep='\t',encoding='latin1',quoting=3,usecols=['np_id','InChIKey'])
j=assoc[assoc.plant.isin(plants)].merge(ing,left_on='item',right_on='np_id')
j=j[j.InChIKey.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]',na=False)]
keys=set(j.InChIKey);short={k[:14] for k in keys}
out=dict(plants=len(plants),links=len(assoc),ingredients=len(ing),linked_keys=len(keys),valid_links=len(j))
for name in ['T21','ATG']:
 a=pd.read_csv('work/'+name+'.csv');y=np.load('work/'+name+'.npz')['Y']
 broad=a.id.isin(short).values;exact=np.array([any(u in keys for u in row.split('|')) for row in a.full])
 assert (exact<=broad).all()
 np.savez('work/'+name+'_plant.npz',broad=broad,exact=exact)
 out[name]=dict(broad=int(sum(broad)),exact=int(sum(exact)),exact_complete=int(sum(exact&np.isfinite(y).all(1))),plants=int(j[j.InChIKey.isin(set('|'.join(a.full).split('|')))].plant.nunique()))
print(out);json.dump(out,open('audit/linkage.json','w'),indent=2)
