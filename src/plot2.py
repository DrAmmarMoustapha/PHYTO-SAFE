import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
navy='#16324A';green='#00726C';rust='#B34824';quiet='#53687C'
plt.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A6B8C2','axes.titleweight':'bold','axes.titlecolor':navy,'xtick.color':quiet,'ytick.color':quiet,'svg.fonttype':'none'})
def save(n):
 for ext in ['png','svg']:plt.savefig('figures/'+n+'.'+ext,dpi=365,bbox_inches='tight',pad_inches=.05)
 plt.close()
fig,ax=plt.subplots(figsize=(8,3.8));ax.axis('off');ax.set(xlim=(0,10),ylim=(0,5))
def box(x,y,w,t,s,color=False):
 ax.add_patch(FancyBboxPatch((x,y),w,1.15,boxstyle='round,pad=.02,rounding_size=.09',facecolor=('#EAF1F8' if color else '#E4F4EF'),edgecolor='none'))
 ax.text(x+w/2,y+.86,t,ha='center',va='center',weight='bold',fontsize=10,color=navy if color else green)
 ax.text(x+w/2,y+.38,s,ha='center',va='center',fontsize=8.5)
def arr(x,y,X,Y):ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='->',color=quiet))
box(.05,3.78,4.7,'Scaffold-separated predictions','Fit on three folds and calibrate on one\nRank records in the remaining fold',True)
box(5.25,3.78,4.7,'Reference assignment','Three records per case\nKeep the first two for every case',True)
arr(4.79,4.35,5.21,4.35)
box(.05,1.93,4.7,'Cost of shortening a review','Upper score for losing the third record\nSort from lowest to highest')
box(5.25,1.93,4.7,'Benefit of extending a review','Lower scores for records four to six\nEnforce prefix order and sort downwards')
arr(7.5,3.73,2.4,3.12);arr(7.5,3.73,7.5,3.12)
box(.05,.08,4.7,'Exchange within each test batch','Require a positive margin for every exchange\nShorten at most 15% of reviews',True)
arr(2.4,1.88,2.4,1.28);arr(7.5,1.88,2.4,1.28)
box(5.25,.08,4.7,'Reveal archived outcomes','Count recoveries, losses and unresolved cases\nRepeat allocation in each bootstrap sample',True)
arr(4.79,.65,5.21,.65);save('Fig1_method')
panels=[('T21','a   Tox21'),('ATG','b   ToxCast ATG'),('Plant','c   Botanical'),('SID','d   SIDER')]
fig,aa=plt.subplots(2,2,figsize=(8,5.4),sharex=True)
keys=['Hybrid','Tuned','MLP','ExactFixed3','PoolFlex','MLPFlex']
for ax,(n,t) in zip(aa.flat,panels):
 df=pd.read_csv('results/'+n+'_effects.csv').set_index('comparator').loc[keys]
 ax.axvline(0,color=quiet,ls='--',lw=1)
 for i,(_,r) in enumerate(df.iterrows()):
  ax.plot(np.array([r.low,r.high])*100,[-i,-i],color=navy,lw=1.35)
  ax.scatter(r['diff']*100,-i,c=green if r['diff']>0 else rust,s=23,zorder=3)
 ax.set_yticks(-np.arange(6),['Hybrid','Tuned','Network','Fixed triple','Pool flex','Network flex'])
 ax.set_title(t,loc='left',fontsize=10);ax.grid(axis='y',alpha=.14);ax.margins(y=.13)
fig.supxlabel('Difference in case recovery (percentage points), with pointwise 95% intervals',fontsize=10);fig.tight_layout();save('Fig2_effects')
fig,aa=plt.subplots(1,2,figsize=(8,3.3))
for ax,(n,title) in zip(aa,[('T21','a   Tox21'),('Plant','b   Botanical holdout')]):
 a=pd.read_csv('results/'+n+'_grid.csv');d=a[a.subset=='all'].pivot(index='rho',columns='cap',values='caught')
 ax.imshow(d,cmap='GnBu',aspect='auto',vmin=d.values.min()-1,vmax=d.values.max()+.2)
 ax.set_xticks(np.arange(len(d.columns)),[int(x*100) for x in d.columns]);ax.set_yticks(np.arange(5),d.index)
 for (i,j),val in np.ndenumerate(d.values):
  ax.text(j,i,str(val),ha='center',va='center',color='white' if val>=(d.values.min()+d.values.max())/2 else navy)
 ax.add_patch(plt.Rectangle((2.52,.52),.96,.96,edgecolor='#F17D27',lw=2.2,fill=False))
 ax.set_title(title,loc='left');ax.set_xlabel('Maximum shortened reviews (%)');ax.set_ylabel('Envelope weight')
fig.tight_layout();save('Fig4_sensitivity')
