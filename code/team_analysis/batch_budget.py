"""Optional extension (exploratory): lowest CLIP margin vs lowest CLIP top-1 logit vs
random, at predefined fixed batch budgets. Labels are used only for scoring.

Rule (fixed before looking at results, from TEAM_PLAN.txt):
  budgets b in {10%, 25%, 50%}; K = floor(b * N) per cohort.
  margin policy: send the K images with the smallest (margin, image_id) to Qwen.
  top-1 policy:  send the K images with the smallest (clip_top1_logit, image_id).
  random:        exact expectation of sending K uniformly chosen images, plus a
                 Monte Carlo 95% range (10,000 draws, seed below).
Uncertainty: 10,000 within-class bootstrap resamples; K stays fixed (N unchanged by
stratified resampling) and both rankings are recomputed on every resample.
Cohorts are analysed separately and never pooled. These cohorts have been inspected
before, so this is an exploratory batch-policy study, not a validated threshold.
Run: python team_analysis/batch_budget.py
"""
import csv
import json
import math
import numpy as np
from common import (RESULTS, LABELS, load, outcome_counts, matched_random_expected,
                    matched_random_mc, stratified_resample)

BUDGETS = [0.10, 0.25, 0.50]
SEED = 20261201
REPS = 10000


def select(score, ids, k):
    order = np.lexsort((ids, score))  # primary key: score; ties broken by image_id
    sel = np.zeros(len(score), bool); sel[order[:k]] = True
    return sel


def analyze(cohort, seed):
    d = load(cohort)
    x, y, n, ids = d["clip"], d["qwen"], d["n"], d["image_id"]
    rows = []
    rng = np.random.default_rng(seed)
    boots = [stratified_resample(d["groups"], rng) for _ in range(REPS)]
    for b_i, b in enumerate(BUDGETS):
        k = math.floor(b * n)
        exp = matched_random_expected(x, y, k)
        mc = matched_random_mc(x, y, k, REPS, seed + 1 + b_i)
        sels = {s: select(d[s], ids, k) for s in ["margin", "top1"]}
        # bootstrap differences
        diffs = {"margin_minus_random": [], "top1_minus_random": [], "margin_minus_top1": []}
        for ix in boots:
            xb, yb = x[ix], y[ix]
            rexp = matched_random_expected(xb, yb, k)
            acc = {}
            for s in ["margin", "top1"]:
                sb = select(d[s][ix], ids[ix], k)
                acc[s] = np.where(sb, yb, xb).mean()
            diffs["margin_minus_random"].append(100 * (acc["margin"] - rexp))
            diffs["top1_minus_random"].append(100 * (acc["top1"] - rexp))
            diffs["margin_minus_top1"].append(100 * (acc["margin"] - acc["top1"]))
        ci = {key: [float(v) for v in np.quantile(val, [0.025, 0.975])] for key, val in diffs.items()}
        overlap = int((sels["margin"] & sels["top1"]).sum())
        for policy in ["margin", "top1", "random"]:
            if policy == "random":
                r = {"accuracy_pct": 100 * exp, "correct": exp * n,
                     "corrections": k / n * int(((x == 0) & (y == 1)).sum()),
                     "harms": k / n * int(((x == 1) & (y == 0)).sum()),
                     "diff_vs_random_pp": 0.0, "diff_ci95_pp": None,
                     "random_mc_95_range_pct": [float(v) for v in 100 * np.quantile(mc, [0.025, 0.975])]}
            else:
                z = np.where(sels[policy], y, x)
                c, h = outcome_counts(x, z)
                r = {"accuracy_pct": 100 * z.mean(), "correct": int(z.sum()), "corrections": c, "harms": h,
                     "diff_vs_random_pp": 100 * (z.mean() - exp), "diff_ci95_pp": ci[f"{policy}_minus_random"],
                     "random_mc_95_range_pct": None}
            rows.append({"cohort": cohort, "budget_pct": int(round(100 * b)), "K": k, "n": n, "policy": policy, **r,
                         "margin_top1_overlap": overlap,
                         "margin_minus_top1_pp": None if policy != "margin" else 100 * (
                             np.where(sels["margin"], y, x).mean() - np.where(sels["top1"], y, x).mean()),
                         "margin_minus_top1_ci95_pp": ci["margin_minus_top1"] if policy == "margin" else None})
    return rows


def write(rows):
    (RESULTS / "batch_budget.json").write_text(json.dumps({"seed": SEED, "reps": REPS, "budgets": BUDGETS, "rows": rows}, indent=2))
    with (RESULTS / "batch_budget.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    name = {"margin": "Lowest margin", "top1": "Lowest top-1 logit", "random": "Random (expected)"}
    md = ["| Cohort | Budget (K) | Policy | Acc. (%) | Corr. | Harm | Δ vs random (pp) [95% CI] |", "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{lrlrrrr}", r"\toprule",
           r"Cohort & $K$ & Policy & Acc. (\%) & Corr. & Harm & $\Delta$ vs random (pp) \\", r"\midrule"]
    prev = None
    for r in rows:
        rnd = r["policy"] == "random"
        cr = f"{r['corrections']:.1f}" if rnd else str(r["corrections"])
        hm = f"{r['harms']:.1f}" if rnd else str(r["harms"])
        if rnd:
            lo, hi = r["random_mc_95_range_pct"]; delta = f"ref. (single-draw 95% range {lo:.2f}–{hi:.2f}%)"; dtex = "---"
        else:
            lo, hi = r["diff_ci95_pp"]; delta = f"{r['diff_vs_random_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            dtex = f"{r['diff_vs_random_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        md.append(f"| {LABELS[r['cohort']]} | {r['budget_pct']}% ({r['K']}) | {name[r['policy']]} | {r['accuracy_pct']:.2f} | {cr} | {hm} | {delta} |")
        key = (r["cohort"], r["budget_pct"])
        if prev is not None and prev[0] != r["cohort"]:
            tex.append(r"\midrule")
        first = prev is None or prev != key
        coh = (LABELS[r["cohort"]].replace("=", "{=}") if (prev is None or prev[0] != r["cohort"]) else "")
        ktxt = f"{r['budget_pct']}\\% ({r['K']})" if first else ""
        tex.append(f"{coh} & {ktxt} & {name[r['policy']]} & {r['accuracy_pct']:.2f} & {cr} & {hm} & {dtex} \\\\")
        prev = key
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Exploratory fixed-budget comparison. For each budget, exactly $K=\lfloor bN\rfloor$ images with the "
            r"lowest score (ties broken by image ID) are sent to Qwen. Random values are exact expectations. "
            r"Brackets: 95\% within-class bootstrap intervals (10{,}000 resamples, rankings recomputed per resample), "
            r"no multiplicity adjustment. Both cohorts were inspected before this analysis.}",
            r"\label{tab:budget_full}", r"\end{table*}"]
    (RESULTS / "batch_budget.md").write_text("\n".join(md) + "\n")
    (RESULTS / "batch_budget.tex").write_text("\n".join(tex) + "\n")
    write_compact(rows)
    print("\n".join(md))
    for r in rows:
        if r["policy"] == "margin":
            lo, hi = r["margin_minus_top1_ci95_pp"]
            print(f"{r['cohort']} {r['budget_pct']}%: margin-top1 {r['margin_minus_top1_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}], overlap {r['margin_top1_overlap']}/{r['K']}")


def write_compact(rows):
    """Single-column main-text table: differences in pp with 95% bootstrap CIs."""
    def cell(v, ci):
        return rf"${v:+.1f}$ {{\scriptsize[${ci[0]:.1f}$, ${ci[1]:.1f}$]}}"
    tex = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{1.5pt}",
           r"\begin{tabular}{lccc}", r"\toprule",
           r"Budget ($K$) & Margin $-$ rand. & Top-1 $-$ rand. & Margin $-$ top-1 \\"]
    for cohort in ["pilot_222", "followup_740"]:
        tex += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\textit{{{LABELS[cohort].replace('=', '{=}')}}}}} \\"]
        for b in sorted({r["budget_pct"] for r in rows}):
            m = next(r for r in rows if r["cohort"] == cohort and r["budget_pct"] == b and r["policy"] == "margin")
            t = next(r for r in rows if r["cohort"] == cohort and r["budget_pct"] == b and r["policy"] == "top1")
            tex.append(rf"{b}\% ({m['K']}) & {cell(m['diff_vs_random_pp'], m['diff_ci95_pp'])} & "
                       rf"{cell(t['diff_vs_random_pp'], t['diff_ci95_pp'])} & "
                       rf"{cell(m['margin_minus_top1_pp'], m['margin_minus_top1_ci95_pp'])} \\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Fixed-budget comparison (exploratory): accuracy differences in pp, with 95\% within-class "
            r"bootstrap intervals (no multiplicity adjustment), when the $K=\lfloor bN\rfloor$ lowest-margin or "
            r"lowest-top-1-logit images are sent to Qwen. "
            r"Per-method accuracy, corrections and harms at each budget are listed in the repository "
            r"(\texttt{team\_analysis/}).}",
            r"\label{tab:budget}", r"\end{table}"]
    (RESULTS / "batch_budget_compact.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = analyze("pilot_222", SEED) + analyze("followup_740", SEED + 100)
    write(rows)
