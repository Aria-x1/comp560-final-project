"""Deterministic exploratory routing evaluation on existing model outputs. No inference."""
from pathlib import Path
import csv,json,hashlib,random,statistics,time,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
p=json.loads((ROOT/'protocol.json').read_text()); source=ROOT/'data/source_predictions.csv'
assert hashlib.sha256(source.read_bytes()).hexdigest()==p['source_sha256']
rows=list(csv.DictReader(source.open()));groups={}
for r in rows:
 r['image_id']=Path(r['image_path']).name
 r['margin']=float(r['clip_logit_margin']);assert math.isfinite(r['margin']) and r['margin']>=0
 r['clip_correct']=int(r['clip_correct']);r['qwen_correct']=int(r['qwen_correct']);r['gt_in_candidates']=int(r['gt_in_candidates'])
 assert r['clip_correct']==int(r['clip_pred_name']==r['gt_name'])
 assert r['qwen_correct']==int(r['qwen_pred_name']==r['gt_name'])
 groups.setdefault(r['gt_name'],[]).append(r)
assert len(groups)==37 and len({r['image_id'] for r in rows})==len(rows)
rng=random.Random(p['sampling_seed']);cal=[];test=[]
for label in sorted(groups):
 picked=rng.sample(sorted(groups[label],key=lambda r:r['image_id']),9);cal+=picked[:3];test+=picked[3:]
assert len(cal)==111 and len(test)==222 and not ({r['image_id'] for r in cal}&{r['image_id'] for r in test})
fresh='--fresh' in sys.argv
if fresh:
 fresh_rows=[json.loads(l) for l in (ROOT/'data/fresh_qwen.jsonl').read_text().splitlines()]
 fresh_map={Path(r['image_path']).name:r for r in fresh_rows}
 assert set(fresh_map)=={r['image_id'] for r in test} and len(fresh_rows)==222
 for r in test:
  q=fresh_map[r['image_id']]
  assert q['gt_name']==r['gt_name'] and abs(q['clip_logit_margin']-r['margin'])<1e-9
  r['historical_qwen_pred_name']=r['qwen_pred_name']
  r['qwen_pred_name']=q['qwen_top1'];r['qwen_correct']=int(q['qwen_top1']==r['gt_name'])
  r['qwen_parse_mode']=q['qwen_parse_mode'];r['candidate_names']=q['candidate_names'];r['candidate_logits']=q['candidate_logits'];r['qwen_response']=q['qwen_response'];r['latency_seconds']=q['latency_seconds']
threshold=statistics.median(r['margin'] for r in cal)
x=np.array([r['clip_correct'] for r in test]);y=np.array([r['qwen_correct'] for r in test]);m=np.array([r['margin'] for r in test]);gate=m<threshold;z=np.where(gate,y,x);n=len(test);k=int(gate.sum())
g=np.random.default_rng(p['sampling_seed']);rand=[]
for _ in range(p['random_repeats']):
 idx=g.choice(n,k,replace=False);q=x.copy();q[idx]=y[idx];rand.append(float(q.mean()))
rand=np.array(rand);expected=x+(k/n)*(y-x)
# Stratified bootstrap of the difference against the exact matched-random expectation.
# Threshold stays fixed; reranking fraction is recomputed on each resample.
g=np.random.default_rng(p['sampling_seed']+1);d=[]
for _ in range(p['bootstrap_repeats']):
 ix=np.concatenate([g.choice(np.arange(j*6,j*6+6),6,replace=True) for j in range(37)]);b=gate[ix];base=x[ix];rer=y[ix];routed=z[ix]
 d.append(100*(routed.mean()-(base.mean()+b.mean()*(rer-base).mean())))
methods=[]
for name,pred,rate in [('CLIP only',x,0),('Always Qwen',y,1),('Margin routing',z,k/n)]:
 methods.append({'method':name,'accuracy_pct':100*float(pred.mean()),'correct':int(pred.sum()),'n':n,'call_rate_pct':100*rate,'calls':int(rate*n),'corrections':int(((x==0)&(pred==1)).sum()),'damages':int(((x==1)&(pred==0)).sum())})
methods.append({'method':'Matched random (expected)','accuracy_pct':100*float(expected.mean()),'correct':None,'n':n,'call_rate_pct':100*k/n,'calls':k,'random_95_range_pct':list(100*np.quantile(rand,[.025,.975]))})
for r,b in zip(test,gate):
 r['route']='rerank' if b else 'keep';r['final_pred']=r['qwen_pred_name'] if b else r['clip_pred_name'];r['final_correct']=int(r['final_pred']==r['gt_name'])
 r['outcome']=('correction' if not r['clip_correct'] and r['final_correct'] else 'damage' if r['clip_correct'] and not r['final_correct'] else 'skipped_correction' if not b and not r['clip_correct'] and r['qwen_correct'] else 'avoided_damage' if not b and r['clip_correct'] and not r['qwen_correct'] else 'unchanged')
summary={'experiment':'exploratory cached-output routing pilot','new_model_calls':0,'source_rows':len(rows),'classes':37,'calibration_n':len(cal),'evaluation_n':n,'threshold_logit_margin':threshold,'calibration_call_fraction':sum(r['margin']<threshold for r in cal)/len(cal),'methods':methods,'candidate_recall_at5_pct':100*sum(r['gt_in_candidates'] for r in test)/n,'fallback_outputs':sum('fallback' in r['qwen_parse_mode'] for r in test),'margin_minus_random_expected_pp':100*float(z.mean()-expected.mean()),'paired_stratified_bootstrap_95_ci_pp':list(np.quantile(d,[.025,.975])),'inference_latency':None,'sampling_seed':p['sampling_seed']}
# Only routing calculation time, explicitly not model latency.
t0=time.perf_counter()
for _ in range(10000):np.where(m<threshold,y,x)
summary['router_only_microseconds_per_batch']=1e6*(time.perf_counter()-t0)/10000
if fresh:
 summary['experiment']='fresh Qwen reranking pilot with frozen cached CLIP candidates'
 summary['new_model_calls']=222
 summary['new_clip_calls']=0
 summary['fresh_qwen_prediction_changes_from_historical']=sum(r['qwen_pred_name']!=r['historical_qwen_pred_name'] for r in test)
 summary['timing']={'all_qwen_seconds':sum(r['latency_seconds'] for r in test),'median_qwen_seconds':statistics.median(r['latency_seconds'] for r in test),'selected_qwen_seconds_sum':sum(r['latency_seconds'] for r in test if r['margin']<threshold),'note':'All-Qwen measured per-image synchronized inference. Selected total is a replay estimate, not a separately timed end-to-end route.'}
 summary['model_metadata']=json.loads((ROOT/'data/fresh_qwen.metadata.json').read_text())
out=ROOT/'results'/('fresh' if fresh else 'cached');out.mkdir(exist_ok=True,parents=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
for name,data in [('calibration',cal),('evaluation',test)]:
 (out/(name+'.json')).write_text(json.dumps(data,indent=2))
 with (out/(name+'.csv')).open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
manifest={'source_sha256':p['source_sha256'],'calibration_ids':[r['image_id'] for r in cal],'evaluation_ids':[r['image_id'] for r in test],'overlap':0}
(out/'sample_manifest.json').write_text(json.dumps(manifest,indent=2))
# Representative examples are selected AFTER metrics, for illustration only.
cases=[]
for kind in ['correction','damage','avoided_damage','skipped_correction','unchanged']:
 candidates=sorted([r for r in test if r['outcome']==kind],key=lambda r:r['image_id'])
 if candidates:cases.append(candidates[0])
(out/'demo_cases.json').write_text(json.dumps(cases,indent=2))
print(json.dumps(summary,indent=2));print('Cases:',[(r['image_id'],r['outcome']) for r in cases])
