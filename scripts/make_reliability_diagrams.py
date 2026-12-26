"""Reliability diagrams (supplementary Fig. S1) from the stored predictions. No inference.
Bars use 10 display bins; the ECE in each title uses 15 bins, as in the manuscript, and is checked
against exploratory_ece_lesion_bootstrap/comparisons.csv.
Usage: python scripts/make_reliability_diagrams.py [output.png]"""
import csv,sys,collections
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
d=ROOT/'outputs/results'
out=Path(sys.argv[1]) if len(sys.argv)>1 else d/'reliability_diagrams.png'
cfg=['C','D','M','C,D','C,M','D,M','C,D,M']
R=collections.defaultdict(list)
for g in '01':
    for r in csv.DictReader(open(f'{d}/predictions_full_stage_gpu{g}.csv')):
        R[r['modality_config']].append((max(float(r[f'prob_{i}']) for i in range(11)),r['label_true']==r['label_pred']))
def bins(v,B):
    n=[0]*B;a=[0]*B;s=[0.]*B
    for q,h in v:
        j=min(int(q*B),B-1);n[j]+=1;a[j]+=h;s[j]+=q
    return n,a,s
def ece(v,B=15):
    n,a,s=bins(v,B);return sum(abs(x-y) for x,y in zip(a,s))/len(v)
ref={r['config']:float(r['reliability_ece_pooled']) for r in csv.DictReader(open(d/'exploratory_ece_lesion_bootstrap/comparisons.csv'))}
fig,ax=plt.subplots(2,4,figsize=(20,10),dpi=130); ax=ax.ravel()
for x,c in zip(ax,cfg):
    v=R[c]; e=ece(v); assert len(v)==5245
    assert c in ref and abs(e-ref[c])<1e-4,(c,e,ref.get(c))
    n,a,_=bins(v,10)
    x.plot([0,1],[0,1],'k--',lw=1,label='perfect calibration')
    x.bar([(j+.5)/10 for j in range(10)],[p/q if q else 0 for p,q in zip(a,n)],width=.09,alpha=.75,edgecolor='black',label='accuracy')
    x.set(xlim=(0,1),ylim=(0,1),xlabel='Confidence',ylabel='Accuracy'); x.set_title(f'{c}  (ECE={e:.3f}, n={len(v)})')
    x.legend(loc='upper left',fontsize=8); print(c,f'{e:.6f}',f'{ref[c]:.6f}',f'{e:.3f}')
ax[7].axis('off')
fig.suptitle('Reliability Diagrams by Modality Configuration (Full stage, pooled across 5 seeds)',fontsize=14)
fig.tight_layout(); fig.savefig(out)
