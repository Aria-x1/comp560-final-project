"""Reproduce the paper analyses, error tables and synchronized paper assets.
CPU only, no model inference.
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
code_root = HERE.parent
print("== error_analysis/make_tables.py", flush=True)
subprocess.run([sys.executable, str(code_root / "error_analysis/make_tables.py"),
                str(code_root / "tables")], cwd=code_root, check=True)

paper = code_root.parent / "paper"
assets = {
    HERE / "results/main_table.tex": paper / "tables/main_table.tex",
    HERE / "figures/fig_accuracy_vs_calls.pdf": paper / "figures/fig_accuracy_vs_calls.pdf",
    HERE / "figures/fig_batch_budget.pdf": paper / "figures/fig_batch_budget.pdf",
}
for source, target in assets.items():
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
print("Done. Analyses and error tables reproduced; paper table/figures synchronized.")
