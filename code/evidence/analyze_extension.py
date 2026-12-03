from pathlib import Path
import json,hashlib,collections,csv
from analyze_evidence import analyze
R=Path(__file__).resolve().parent
p=json.loads((R/'extension_protocol.json').read_text());raw=[json.loads(s) for s in (R/'data/fresh_qwen.jsonl').read_text().splitlines()]
meta=json.loads((R/'data/fresh_qwen.metadata.json').read_text())
assert hashlib.sha256((R/'data/inputs.jsonl').read_bytes()).hexdigest()==meta['input_sha256']
ids=[Path(q['image_path']).name for q in raw]
assert len(raw)==len(set(ids))==740 and ids==p['new_evaluation_ids']
assert not(set(ids)&set(p['excluded_old_ids']))
rows=[]
source={Path(q['image_path']).name:q for q in csv.DictReader((R.parent/'data/source_predictions.csv').open())}
inputs=[json.loads(s) for s in (R/'data/inputs.jsonl').read_text().splitlines()]
assert len(inputs)==740
for a,b in zip(inputs,raw):
 for key in ['image_path','gt_name','candidate_names','candidate_logits']:assert a[key]==b[key]
for q in raw:
 original=source[Path(q['image_path']).name]
 assert original['gt_name']==q['gt_name'] and original['clip_pred_name']==q['clip_top1_name']
 assert float(original['clip_logit_margin'])==q['clip_logit_margin']
 assert q['qwen_top1'] in q['candidate_names']
 assert q['gt_in_candidates']==(q['gt_name'] in q['candidate_names'])
 assert abs(q['candidate_logits'][0]-q['candidate_logits'][1]-q['clip_logit_margin'])<1e-9
 rows.append({'image_id':Path(q['image_path']).name,'gt_name':q['gt_name'],'clip_pred_name':q['clip_top1_name'],'qwen_pred_name':q['qwen_top1'],'clip_correct':int(q['clip_top1_name']==q['gt_name']),'qwen_correct':int(q['qwen_top1']==q['gt_name']),'margin':q['clip_logit_margin'],'gt_in_candidates':int(q['gt_in_candidates']),'qwen_parse_mode':q['qwen_parse_mode'],'latency_seconds':q['latency_seconds']})
assert set(collections.Counter(q['gt_name'] for q in rows).values())=={20}
result=analyze(rows,'fresh_740',20261122)
result['fresh_inference_calls']=740;result['new_clip_calls']=0
result['fallback_outputs']=sum('fallback' in q['qwen_parse_mode'] for q in rows)
result['model_metadata']=meta
result['sum_qwen_seconds']=sum(q['latency_seconds'] for q in rows)
result['claim_boundary']='Disjoint fixed follow-up images, same model and calibration. Images belong to a previously studied pool; not a pristine external benchmark.'
(R/'results/fresh_740.json').write_text(json.dumps(result,indent=2));(R/'results/fresh_740_evaluation.json').write_text(json.dumps(rows,indent=2))
d=json.loads((R/'results/evidence_summary.json').read_text());d['extension']=result;d['new_740_inference_status']='complete';d['new_fresh_model_calls_this_extension']=740
(R/'results/evidence_summary.json').write_text(json.dumps(d,indent=2))
print('Validated exact frozen image order, 20/class, candidate margin arithmetic, input checksum, and all predictions.')
