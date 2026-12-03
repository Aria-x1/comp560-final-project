"""Paper figures. Reads evidence/results/fresh_{222,740}.json (handoff budget sweep)
and team_analysis/results/batch_budget.json. Run: python team_analysis/make_figures.py
"""
import json
import os
from pathlib import Path
from common import ROOT, RESULTS, FIGURES, LABELS

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated 2-slot categorical palette (dataviz reference palette slots 1-2) + neutral ink.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name):
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_accuracy_vs_calls():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, key, cohort in zip(axs, ["fresh_222", "fresh_740"], ["pilot_222", "followup_740"]):
        d = json.loads((ROOT / f"evidence/results/{key}.json").read_text())
        c = d["curve"]
        x = [p["actual_call_rate_pct"] for p in c]
        acc = [p["accuracy_pct"] for p in c]
        rnd = [p["matched_random_expected_pct"] for p in c]
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.axhline(d["clip_accuracy_pct"], color=MUTED, ls=":", lw=1.2, label="CLIP only")
        ax.plot(x, rnd, ls="--", color=INK2, lw=1.4, marker="D", ms=3.5, label="Matched random (expected)")
        ax.plot(x, acc, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1, label="Margin routing", zorder=4)
        ax.scatter([x[3]], [acc[3]], s=110, facecolors="none", edgecolors=INK, lw=1.2, zorder=5)
        ax.annotate(f"primary t=3.28\n{c[3]['correct']}/{d['n']}, {c[3]['calls']} calls",
                    (x[3], acc[3]), xytext=(8, 30 if cohort == "pilot_222" else 12), textcoords="offset points", va="bottom", fontsize=7.5, color=INK)
        dy = 10 if cohort == "pilot_222" else -10
        ax.annotate(f"Always Qwen {acc[-1]:.2f}%", (x[-1], acc[-1]), xytext=(0, dy), textcoords="offset points",
                    ha="right", va="bottom" if dy > 0 else "top", fontsize=7.5, color=INK2)
        ax.set_title(LABELS[cohort]); ax.set_xlabel("Images sent to Qwen (%)")
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlim(-3, 103); ax.set_ylim(86, 93)
    axs[0].set_ylabel("Top-1 accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig_accuracy_vs_calls")


def fig_batch_budget():
    rows = json.loads((RESULTS / "batch_budget.json").read_text())["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, cohort in zip(axs, ["pilot_222", "followup_740"]):
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=1, ls="--")
        budgets = sorted({r["budget_pct"] for r in rows})
        for off, pol, col, lab in [(-0.12, "margin", BLUE, "Lowest margin"), (0.12, "top1", ORANGE, "Lowest top-1 logit")]:
            sel = [next(r for r in rows if r["cohort"] == cohort and r["budget_pct"] == b and r["policy"] == pol) for b in budgets]
            y = np.array([r["diff_vs_random_pp"] for r in sel]); ci = np.array([r["diff_ci95_pp"] for r in sel])
            xs = np.arange(len(budgets)) + off
            ax.errorbar(xs, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o", color=col, ms=5, mec="white",
                        mew=1, elinewidth=1.4, capsize=2.5, label=lab)
        ks = [next(r["K"] for r in rows if r["cohort"] == cohort and r["budget_pct"] == b) for b in budgets]
        ax.set_xticks(range(len(budgets)), [f"{b}%\nK={k}" for b, k in zip(budgets, ks)])
        ax.set_title(LABELS[cohort]); ax.set_xlabel("Fixed batch budget")
    axs[0].set_ylabel("Accuracy minus random (pp)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_batch_budget")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_accuracy_vs_calls(); fig_batch_budget()
    print("Saved team_analysis/figures/fig_accuracy_vs_calls.{pdf,png,svg} and fig_batch_budget.{pdf,png,svg}")
