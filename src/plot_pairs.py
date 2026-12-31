"""Plot paired counts from the aggregate Tox21 comparisons."""
import numpy as np,pandas as pd,matplotlib
from pathlib import Path
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'svg.fonttype':'none','font.size':9,'text.color':'#173248','axes.labelcolor':'#173248','xtick.color':'#173248','ytick.color':'#173248'})
a=pd.read_csv('results/T21_effects.csv').set_index('comparator')
a['net']=a.wins-a.losses
keys=['Pool','MLP','ET','CatBoost','LR','RawPool','Hybrid','Tuned','ExactFixed3','MarginalMix','Entropy','Prevalence','PoolFlex','MLPFlex','ETFlex','CatBoostFlex','LRFlex','RawPoolFlex','HybridFlex','TunedFlex']
labels=['Pooled scores','Network','Extra Trees','CatBoost','Logistic regression','Raw pool','Hybrid v1','Tuned hybrid','Fixed triple','Marginal mixture','Closest to 0.5','Training prevalence','Pooled scores','Network','Extra Trees','CatBoost','Logistic regression','Raw pool','Hybrid v1','Tuned hybrid']
a=a.loc[keys];y=np.arange(20);y[12:]+=2
fig,ax=plt.subplots(figsize=(8,6.45))
ax.set_xlim(-66,175);ax.set_ylim(-1.6,22);ax.invert_yaxis()
ax.barh(y,-a.losses,height=.65,color='#AE4827',label='Comparator only')
ax.barh(y,a.wins,height=.65,color='#00766A',label='PHYTO-SAFE only')
ax.axvline(0,color='#496078',lw=.8)
ax.set_yticks(y,labels,fontsize=9)
for i,(_,r) in enumerate(a.iterrows()):
 if r.losses:ax.text(-r.losses-2,y[i],str(r.losses),va='center',ha='right',fontsize=8)
 ax.text(r.wins+2,y[i],str(r.wins),va='center',fontsize=8)
 ax.text(168,y[i],'%+d'%r.net,ha='center',va='center',weight='bold',fontsize=8)
for yy,txt in [(-1.12,'Uniform depth'),(12.55,'Flexible depth')]:
 ax.text(-64,yy,txt,weight='bold',va='center')
 ax.text(168,yy,'Net',ha='center',weight='bold',va='center')
ax.set_xticks([]);ax.tick_params(length=0)
ax.spines[:].set_visible(False)
ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.005),ncol=2)
fig.tight_layout()
for ext in ['png','svg']:fig.savefig('figures/Fig3_pairs.'+ext,dpi=365,bbox_inches='tight',pad_inches=.05)
print('Paired figure rendered.')
