"""B deliverables 2-3: main comparison table, matched-random check, corrections/harm,
uncertainty. Recomputes everything from tables/*.csv and cross-checks the
handoff outputs (results/fresh/summary.json, evidence/results/fresh_*.json).
No model inference. Run: python team_analysis/main_results.py
"""
import csv
import json
import numpy as np
from common import (ROOT, RESULTS, PRIMARY_THRESHOLD, LABELS, load, outcome_counts,
                    matched_random_expected, matched_random_mc, sign_test_two_sided,
                    stratified_resample)

MC_REPS = 10000
MC_SEED = 20261201  # new seed for the follow-up random-range check (recorded here)
# Bootstrap seeds are the ones used by evidence/analyze_evidence.py, so the
# recomputed intervals can be compared exactly with the handoff outputs.
BOOT_SEED = {"pilot_222": 20261120, "followup_740": 20261122}
RECORDED = {"pilot_222": ROOT / "evidence/results/fresh_222.json",
            "followup_740": ROOT / "evidence/results/fresh_740.json"}


def boot_primary_diff(d, seed, reps=10000):
    x, y, gate = d["clip"], d["qwen"], d["primary_selected"]
    z = np.where(gate, y, x)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        ix = stratified_resample(d["groups"], rng)
        out[b] = 100 * (z[ix].mean() - (x[ix].mean() + gate[ix].mean() * (y[ix] - x[ix]).mean()))
    return np.quantile(out, [0.025, 0.975])


def analyze(cohort):
    d = load(cohort)
    x, y, gate, n = d["clip"], d["qwen"], d["primary_selected"], d["n"]
    z = np.where(gate, y, x)
    k = int(gate.sum())
    rows = []
    for name, final, calls in [("CLIP only", x, 0), ("Always Qwen", y, n), ("Margin routing (t=3.28125)", z, k)]:
        c, h = outcome_counts(x, final)
        rows.append({"cohort": cohort, "method": name, "correct": int(final.sum()), "n": n,
                     "accuracy_pct": 100 * final.mean(), "qwen_calls": calls,
                     "call_rate_pct": 100 * calls / n, "corrections": c, "harms": h, "net": c - h,
                     "sign_test_p_vs_clip": None if name == "CLIP only" else sign_test_two_sided(c, h)})
    exp = matched_random_expected(x, y, k)
    mc = matched_random_mc(x, y, k, MC_REPS, MC_SEED)
    exp_corr = k / n * int(((x == 0) & (y == 1)).sum())
    exp_harm = k / n * int(((x == 1) & (y == 0)).sum())
    rows.append({"cohort": cohort, "method": "Matched random (expected)", "correct": exp * n, "n": n,
                 "accuracy_pct": 100 * exp, "qwen_calls": k, "call_rate_pct": 100 * k / n,
                 "corrections": exp_corr, "harms": exp_harm, "net": exp_corr - exp_harm,
                 "sign_test_p_vs_clip": None,
                 "random_mc_95_range_pct": list(100 * np.quantile(mc, [0.025, 0.975])),
                 "random_mc_mean_pct": 100 * mc.mean()})
    ci = boot_primary_diff(d, BOOT_SEED[cohort])
    strata = []
    for label, sel in [("low margin (routed)", gate), ("high margin (kept)", ~gate)]:
        c = int(((x == 0) & (y == 1) & sel).sum()); h = int(((x == 1) & (y == 0) & sel).sum())
        strata.append({"stratum": label, "n": int(sel.sum()), "clip_acc_pct": 100 * x[sel].mean(),
                       "qwen_acc_pct": 100 * y[sel].mean(), "corrections_if_called": c,
                       "harms_if_called": h})
    summary = {"cohort": cohort, "n": n, "threshold": PRIMARY_THRESHOLD, "qwen_calls": k,
               "margin_minus_random_pp": 100 * (z.mean() - exp), "bootstrap_95_ci_pp": list(ci),
               "bootstrap_seed": BOOT_SEED[cohort], "random_mc_seed": MC_SEED, "strata": strata}

    # Cross-check against the handoff outputs: every headline number must agree.
    rec = json.loads(RECORDED[cohort].read_text())
    prim = rec["curve"][3]
    assert prim["threshold"] == PRIMARY_THRESHOLD and prim["calls"] == k and prim["correct"] == int(z.sum())
    assert prim["corrections"] == rows[2]["corrections"] and prim["damages"] == rows[2]["harms"]
    assert abs(prim["matched_random_expected_pct"] - 100 * exp) < 1e-9
    assert abs(rec["clip_accuracy_pct"] - 100 * x.mean()) < 1e-9
    assert abs(rec["always_qwen_accuracy_pct"] - 100 * y.mean()) < 1e-9
    assert abs(100 * mc.mean() - 100 * exp) < 0.1, "Monte Carlo disagrees with closed form"
    summary["bootstrap_matches_handoff"] = bool(np.allclose(ci, prim["pointwise_95_ci_pp"]))
    assert summary["bootstrap_matches_handoff"], "Bootstrap interval mismatch"
    if cohort == "pilot_222":
        s = json.loads((ROOT / "results/fresh/summary.json").read_text())
        m = {r["method"]: r for r in s["methods"]}
        assert m["CLIP only"]["correct"] == int(x.sum()) and m["Always Qwen"]["correct"] == int(y.sum())
        assert m["Margin routing"]["correct"] == int(z.sum()) and m["Margin routing"]["calls"] == k
        summary["handoff_random_95_range_pct"] = m["Matched random (expected)"]["random_95_range_pct"]
    return rows, summary


def fmt_p(p):
    return "" if p is None else ("%.2f" % p)


def write_tables(all_rows, summaries):
    with (RESULTS / "main_table.csv").open("w", newline="") as f:
        keys = ["cohort", "method", "correct", "n", "accuracy_pct", "qwen_calls", "call_rate_pct",
                "corrections", "harms", "net", "sign_test_p_vs_clip"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(all_rows)
    (RESULTS / "main_results.json").write_text(json.dumps({"rows": all_rows, "summaries": summaries}, indent=2))

    md = ["| Cohort | Method | Correct | Acc. (%) | Qwen calls | Corr. | Harm | Net | p vs CLIP |",
          "|---|---|---|---|---|---|---|---|---|"]
    short = {"CLIP only": "CLIP only", "Always Qwen": "Always Qwen",
             "Margin routing (t=3.28125)": r"Margin gate", "Matched random (expected)": "Random (exp.)"}
    tex = [r"\begin{table}[!htbp]", r"\centering", r"\small",
           r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Method & Acc.\,(\%) & Calls & Corr. & Harm & Net \\"]
    for cohort, s in summaries.items():
        rs = [r for r in all_rows if r["cohort"] == cohort]
        tex += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{LABELS[cohort].replace('=', '{=}')}}}}} \\"]
        for i, r in enumerate(rs):
            rnd = r["method"].startswith("Matched")
            corr = f"{r['corrections']:.1f}" if rnd else str(r["corrections"])
            harm = f"{r['harms']:.1f}" if rnd else str(r["harms"])
            net = f"{r['net']:+.1f}" if rnd else f"{r['net']:+d}"
            correct = f"{r['correct']:.1f}" if rnd else str(r["correct"])
            md.append(f"| {LABELS[cohort]} | {r['method']} | {correct}/{r['n']} | {r['accuracy_pct']:.2f} | "
                      f"{r['qwen_calls']} ({r['call_rate_pct']:.1f}%) | {corr} | {harm} | {net} | {fmt_p(r['sign_test_p_vs_clip'])} |")
            net = "0" if r["method"] == "CLIP only" else f"${net}$"
            tex.append(f"{short[r['method']]} & {r['accuracy_pct']:.2f} & {r['qwen_calls']} & {corr} & {harm} & {net} \\\\")
        lo, hi = s["bootstrap_95_ci_pp"]
        md.append(f"| {LABELS[cohort]} | Margin − random | | {s['margin_minus_random_pp']:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}] | | | | | |")
        tex.append(rf"\multicolumn{{6}}{{l}}{{\quad Margin $-$ random: ${s['margin_minus_random_pp']:+.2f}$\,pp, 95\% CI $[{lo:+.2f}, {hi:+.2f}]$}} \\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Main comparison on the two disjoint cohorts (never pooled). Corr./Harm: changes relative "
            r"to CLIP only; the margin gate uses $m<3.28125$. Matched-random values are exact expectations; intervals use 10{,}000 within-class "
            r"bootstrap resamples with the threshold fixed.}",
            r"\label{tab:main}", r"\end{table}"]
    (RESULTS / "main_table.md").write_text("\n".join(md) + "\n")
    (RESULTS / "main_table.tex").write_text("\n".join(tex) + "\n")
    return "\n".join(md)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], {}
    for cohort in ["pilot_222", "followup_740"]:
        rows, s = analyze(cohort)
        all_rows += rows; summaries[cohort] = s
    print(write_tables(all_rows, summaries))
    for c, s in summaries.items():
        rnd = [r for r in all_rows if r["cohort"] == c][-1]
        print(c, "random MC 95% range (pct):", [round(float(v), 2) for v in rnd["random_mc_95_range_pct"]],
              "| bootstrap CI matches handoff:", s["bootstrap_matches_handoff"])
        for st in s["strata"]:
            print("  ", st)
    print("PASS: all headline numbers agree with the handoff outputs.")
