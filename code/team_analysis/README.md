# team_analysis (B: quantitative analysis)

CPU only, no model calls. Reads `tables/*.csv` and `evidence/results/*.json`.

```bash
python run_all.py --plots                    # handoff pipeline (regenerates inputs)
python team_analysis/run_team_analysis.py    # everything below
```

Tested on macOS (Darwin 25.6), Python 3.12.16, numpy 2.3.5, matplotlib 3.11.2.

The runner also regenerates `error_analysis/*.csv` and synchronizes the main
table and PDF figures into `paper/`. Compile `paper/main.tex` after this step.
The `PASS` line belongs to the main-result check; successful completion ends
with the runner's `Done` message after all stages finish.

| Script | Output | Purpose |
|---|---|---|
| `main_results.py` | `results/main_table.{csv,md,tex}`, `results/main_results.json` | Main comparison table; recomputes accuracy, corrections/harms, matched-random expectation (closed form + 10,000-draw Monte Carlo), within-class bootstrap CI, McNemar sign test; **asserts** agreement with the handoff outputs |
| `batch_budget.py` | `results/batch_budget.{csv,md,tex,json}` | Exploratory extension: lowest margin vs lowest CLIP top-1 logit vs random at fixed K = floor(b·N), b ∈ {10, 25, 50}% |
| `make_figures.py` | `figures/fig_accuracy_vs_calls.*`, `figures/fig_batch_budget.*` | Paper figures (PDF for LaTeX, PNG/SVG for preview) |

Rules fixed before running: cohorts never pooled; ties broken by `image_id`;
labels used only for scoring; seeds recorded in each script
(bootstrap seeds 20261120/20261122 reuse the handoff's so intervals match
exactly; new analyses use 20261201). The batch-budget study is exploratory:
both cohorts were already inspected, and intervals are pointwise with no
multiplicity adjustment.
