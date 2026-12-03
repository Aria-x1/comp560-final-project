"""Export portable per-image CSVs for the team. Uses only the standard library."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tables"
OUT.mkdir(exist_ok=True)
THRESHOLD = 3.28125

def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

for cohort, path in [("pilot_222", ROOT / "data/fresh_qwen.jsonl"), ("followup_740", ROOT / "evidence/data/fresh_qwen.jsonl")]:
    rows = []
    for line in path.read_text().splitlines():
        q = json.loads(line)
        clip_ok = q["clip_top1_name"] == q["gt_name"]
        qwen_ok = q["qwen_top1"] == q["gt_name"]
        selected = q["clip_logit_margin"] < THRESHOLD
        outcome = "correction" if not clip_ok and qwen_ok else "harm" if clip_ok and not qwen_ok else "both_correct" if clip_ok else "both_wrong"
        rows.append({
            "cohort": cohort, "image_id": Path(q["image_path"]).name, "true_breed": q["gt_name"],
            "clip_prediction": q["clip_top1_name"], "qwen_prediction": q["qwen_top1"],
            "clip_correct": int(clip_ok), "qwen_correct": int(qwen_ok),
            "clip_top1_logit": q["candidate_logits"][0], "clip_top2_logit": q["candidate_logits"][1],
            "margin": q["clip_logit_margin"], "primary_selected": int(selected),
            "primary_correct": int(qwen_ok if selected else clip_ok), "qwen_effect_if_called": outcome,
            "gt_in_top5": int(q["gt_name"] in q["candidate_names"]),
            "candidate_names_json": json.dumps(q["candidate_names"]), "parse_mode": q["qwen_parse_mode"],
        })
    assert len(rows) == (222 if cohort == "pilot_222" else 740)
    write(cohort + ".csv", rows)
cal = json.loads((ROOT / "results/fresh/calibration.json").read_text())
write("calibration_111.csv", [{"image_id": x["image_id"], "true_breed": x["gt_name"], "margin": x["margin"]} for x in cal])
print("Exported pilot_222.csv, followup_740.csv and calibration_111.csv. Image IDs are portable basenames.")
