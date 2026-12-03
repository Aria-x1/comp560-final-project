"""Exploratory budget sensitivity and disjoint historical-record audit.
No inference; no threshold selection based on evaluation accuracy.
"""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/results';OUT.mkdir(exist_ok=True)
protocol=json.loads((ROOT/'evidence/extension_protocol.json').read_text())
assert hashlib.sha256((ROOT/'data/source_predictions.csv').read_bytes()).hexdigest()==protocol['original_source_sha256']
cal=json.loads((ROOT/'results/fresh/calibration.json').read_text())
fresh=json.loads((ROOT/'results/fresh/evaluation.json').read_text())
excluded=set(protocol['excluded_old_ids'])|set(protocol['new_evaluation_ids'])
historical=[]
for r in csv.DictReader((ROOT/'data/source_predictions.csv').open()):
 r['image_id']=Path(r['image_path']).name
 if r['image_id'] in excluded:continue
 r['margin']=float(r['clip_logit_margin'])
 for k in ['clip_correct','qwen_correct','gt_in_candidates']:r[k]=int(r[k])
 assert r['clip_correct']==int(r['clip_pred_name']==r['gt_name']) and r['qwen_correct']==int(r['qwen_pred_name']==r['gt_name'])
 historical.append(r)
assert len(historical)==2396 and not ({r['image_id'] for r in historical}&excluded)
targets=np.array(protocol['sensitivity_budget_targets']);thresholds=np.quantile([r['margin'] for r in cal],targets,method='linear');thresholds[0]=-np.inf;thresholds[-1]=np.inf
assert thresholds[3]==3.28125

def analyze(rows,name,seed):
 x=np.array([r['clip_correct'] for r in rows]);y=np.array([r['qwen_correct'] for r in rows]);m=np.array([r['margin'] for r in rows]);n=len(x)
 gates=m[None,:]<thresholds[:,None];pred=np.where(gates,y[None,:],x[None,:]);rates=gates.mean(axis=1);acc=pred.mean(axis=1);random=x.mean()+rates*(y-x).mean()
 groups=[np.array([i for i,r in enumerate(rows) if r['gt_name']==label]) for label in sorted({r['gt_name'] for r in rows})]
 boot=np.empty((10000,len(targets)));rng=np.random.default_rng(seed)
 for b in range(10000):
  ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);br=gates[:,ix].mean(axis=1);boot[b]=100*(pred[:,ix].mean(axis=1)-(x[ix].mean()+br*(y[ix]-x[ix]).mean()))
 ci=np.quantile(boot,[.025,.975],axis=0).T
 points=[]
 for j,target in enumerate(targets):
  z=pred[j];gate=gates[j]
  points.append({'calibration_budget_target_pct':100*target,'threshold':float(thresholds[j]) if np.isfinite(thresholds[j]) else ('none' if j==0 else 'all'),'calls':int(gate.sum()),'actual_call_rate_pct':100*rates[j],'correct':int(z.sum()),'accuracy_pct':100*acc[j],'macro_accuracy_pct':100*np.mean([z[g].mean() for g in groups]),'matched_random_expected_pct':100*random[j],'margin_minus_random_pp':100*(acc[j]-random[j]),'pointwise_95_ci_pp':ci[j].tolist(),'corrections':int(((x==0)&(z==1)).sum()),'damages':int(((x==1)&(z==0)).sum())})
 strata=[]
 for label,sel in [('Rerank: low margin',gates[3]),('Keep: high margin',~gates[3])]:
  strata.append({'group':label,'n':int(sel.sum()),'clip_correct':int(x[sel].sum()),'qwen_correct':int(y[sel].sum()),'clip_accuracy_pct':100*float(x[sel].mean()),'qwen_accuracy_pct':100*float(y[sel].mean()),'corrections':int(((x==0)&(y==1)&sel).sum()),'damages':int(((x==1)&(y==0)&sel).sum()),'net_correct_change':int((y[sel]-x[sel]).sum())})
 result={'dataset':name,'n':n,'classes':len(groups),'class_n_min':min(map(len,groups)),'class_n_max':max(map(len,groups)),'clip_accuracy_pct':100*x.mean(),'always_qwen_accuracy_pct':100*y.mean(),'candidate_recall_at5_pct':100*np.mean([r['gt_in_candidates'] for r in rows]),'new_inference_in_this_analysis':0,'curve':points,'strata':strata,'bootstrap_seed':seed,'interval_note':'Pointwise conditional bootstrap, fixed thresholds, 10000 within-class resamples. Supplementary exploratory analysis, no multiple-comparison adjustment.'}
 (OUT/(name+'.json')).write_text(json.dumps(result,indent=2))
 with (OUT/(name+'_curve.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
 print(name,'N',n,'CLIP',result['clip_accuracy_pct'],'always',result['always_qwen_accuracy_pct'],flush=True)
 print('primary',points[3],flush=True);print('strata',strata,flush=True)
 return result

if __name__=='__main__':
 fresh_result=analyze(fresh,'fresh_222',20261120)
 old=json.loads((ROOT/'results/fresh/summary.json').read_text())
 assert abs(fresh_result['curve'][3]['margin_minus_random_pp']-old['margin_minus_random_expected_pp'])<1e-10
 assert np.allclose(fresh_result['curve'][3]['pointwise_95_ci_pp'],old['paired_stratified_bootstrap_95_ci_pp'])
 historical_result=analyze(historical,'historical_2396',20261121)
 (OUT/'historical_ids.json').write_text(json.dumps([r['image_id'] for r in historical],indent=2))
 (OUT/'evidence_summary.json').write_text(json.dumps({'fresh':fresh_result,'historical':historical_result,'primary_target_pct':50,'new_740_inference_status':'pending connection','no_pooling_between_fresh_and_historical':True},indent=2))
