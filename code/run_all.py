"""Reproduce the saved-output analyses on CPU. Never loads CLIP or Qwen."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--plots", action="store_true", help="Also regenerate figures; requires requirements-plots.txt")
args = parser.parse_args()
for name in ["evidence/results", "evidence/figures", "tables", "verification", ".matplotlib"]:
    (ROOT / name).mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env["MPLCONFIGDIR"] = str(ROOT / ".matplotlib")
steps = [
    ["run_pilot.py", "--fresh"],
    ["evidence/analyze_evidence.py"],
    ["evidence/analyze_extension.py"],
    ["export_team_tables.py"],
    ["check_results.py"],
]
if args.plots:
    steps.append(["evidence/plot_evidence.py"])
started = time.perf_counter()
records = []
for i, step in enumerate(steps, 1):
    print(f"[{i}/{len(steps)}] {' '.join(step)}", flush=True)
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, *step], cwd=ROOT, env=env, capture_output=True, text=True)
    log = ROOT / "verification" / f"{i:02d}_{Path(step[0]).stem}.log"
    log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    records.append({"command": step, "exit_code": proc.returncode, "seconds": round(time.perf_counter() - start, 3), "log": str(log.relative_to(ROOT))})
    if proc.returncode:
        print(proc.stdout + proc.stderr)
        raise SystemExit(f"Step failed. See {log}")
    print(f"  OK ({records[-1]['seconds']:.1f}s)", flush=True)
report = {"mode": "CPU evaluation of recorded outputs", "new_model_calls": 0, "python": sys.version.split()[0], "total_seconds": round(time.perf_counter() - started, 3), "steps": records}
(ROOT / "verification/run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Complete. Results: results/fresh/, evidence/results/, tables/. No model inference was run.")
