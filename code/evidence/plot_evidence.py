from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
D=json.loads((R/'results/evidence_summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelsize':12,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(R/f'figures/{name}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
for ax,key,title in zip(axs,['fresh','extension'],['Fresh Qwen outputs: 222 images','Fresh follow-up: 740 other images']):
 d=D[key];c=d['curve'];x=[p['actual_call_rate_pct'] for p in c];y=[p['accuracy_pct'] for p in c];rand=[p['matched_random_expected_pct'] for p in c]
 ax.plot(x,y,'o-',color='#111111',lw=2,label='Margin routing')
 ax.plot(x,rand,'D--',color='#777777',ms=4,lw=1.5,label='Matched random expectation')
 ax.axhline(d['clip_accuracy_pct'],color='#777777',ls=':',label='CLIP only')
 ax.scatter([x[3]],[y[3]],s=160,facecolors='none',edgecolors='#111111',lw=1.6,zorder=5)
 for j in [1,2,3]:ax.annotate(f'{y[j]:.2f}%',(x[j],y[j]),xytext=(0,12),textcoords='offset points',ha='center',fontsize=11)
 ax.set(title=title,xlabel='Actual Qwen call rate (%)',xlim=(-2,102),ylim=(86,94));ax.set_xticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.18);ax.legend(loc='upper right',fontsize=9)
axs[0].set_ylabel('Accuracy (%)');fig.text(.5,-.02,'Exploratory budget sweep. Ring marks original 50% calibration target. Same Qwen settings and calibration; disjoint evaluation cohorts.',ha='center',fontsize=10);fig.tight_layout();save(fig,'budget_accuracy')
fig,axs=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
for ax,key,title in zip(axs,['fresh','extension'],['Fresh: 222 images','Fresh follow-up: 740 images']):
 c=D[key]['curve'];inds=[2,3,6];fix=np.diff([0]+[c[j]['corrections'] for j in inds]);harm=np.diff([0]+[c[j]['damages'] for j in inds]);N=np.diff([0]+[c[j]['calls'] for j in inds]);base=np.arange(3)
 ax.bar(base-.18,100*fix/N,.35,color='#333333',label='Corrections');ax.bar(base+.18,100*harm/N,.35,color='#AAAAAA',label='Damaged predictions')
 for j in range(3):
  ax.text(j-.18,100*fix[j]/N[j]+.7,f'{fix[j]}/{N[j]}',ha='center',fontsize=10);ax.text(j+.18,100*harm[j]/N[j]+.7,f'{harm[j]}/{N[j]}',ha='center',fontsize=10)
 ax.set_xticks(base,['Lowest margins\nbelow 25% cutoff','Additional images\n25% to 50% cutoff','Highest margins\nabove 50% cutoff']);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_ylim(0,30);ax.legend(fontsize=10)
axs[0].set_ylabel('Fraction of images in each band (%)');fig.text(.5,-.03,'Disjoint bands use thresholds from the same 111 calibration images. Labels show raw counts / band size.',ha='center',fontsize=10);fig.tight_layout();save(fig,'corrections_and_damage')
fig,axs=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
for ax,key,title in zip(axs,['fresh','extension'],['Fresh: 222 images','Fresh follow-up: 740 images']):
 c=D[key]['curve'][1:-1];x=np.arange(len(c));y=np.array([p['margin_minus_random_pp'] for p in c]);ci=np.array([p['pointwise_95_ci_pp'] for p in c]);ax.axhline(0,color='#888888',ls='--');ax.errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],fmt='o',color='#111111',capsize=5);ax.set_xticks(x,[str(int(p['calibration_budget_target_pct']))+'%' for p in c]);ax.set(title=title,xlabel='Calibration budget target');ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('Margin minus matched random (percentage points)');fig.text(.5,-.03,'Pointwise 95% within-class bootstrap intervals, fixed thresholds, 10,000 resamples. Exploratory; no multiplicity adjustment.',ha='center',fontsize=10);fig.tight_layout();save(fig,'uncertainty')
print('Saved three figures as PNG, vector PDF and SVG.')
