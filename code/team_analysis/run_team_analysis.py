"""One command for every result B reports. CPU only, no model inference.
Prerequisite: python run_all.py --plots   (regenerates tables/ and evidence/results/)
Run:          python team_analysis/run_team_analysis.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ["main_results.py", "batch_budget.py", "make_figures.py"]:
    print(f"== {script}", flush=True)
    subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)
print("Done. Outputs: team_analysis/results/ and team_analysis/figures/")
