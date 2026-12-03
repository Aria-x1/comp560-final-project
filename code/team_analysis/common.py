"""Shared loaders for team analyses. Reads only tables/*.csv (no model inference)."""
from pathlib import Path
import csv
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TA = ROOT / "team_analysis"
RESULTS = TA / "results"
FIGURES = TA / "figures"
PRIMARY_THRESHOLD = 3.28125
COHORTS = {"pilot_222": ROOT / "tables/pilot_222.csv", "followup_740": ROOT / "tables/followup_740.csv"}
LABELS = {"pilot_222": "Pilot (N=222)", "followup_740": "Follow-up (N=740)"}


def load(cohort):
    rows = list(csv.DictReader(COHORTS[cohort].open()))
    d = {
        "image_id": np.array([r["image_id"] for r in rows]),
        "true_breed": np.array([r["true_breed"] for r in rows]),
        "clip": np.array([int(r["clip_correct"]) for r in rows]),
        "qwen": np.array([int(r["qwen_correct"]) for r in rows]),
        "margin": np.array([float(r["margin"]) for r in rows]),
        "top1": np.array([float(r["clip_top1_logit"]) for r in rows]),
        "primary_selected": np.array([int(r["primary_selected"]) for r in rows]).astype(bool),
        "primary_correct": np.array([int(r["primary_correct"]) for r in rows]),
    }
    # Internal consistency of the exported table.
    assert np.array_equal(d["primary_selected"], d["margin"] < PRIMARY_THRESHOLD)
    assert np.array_equal(d["primary_correct"], np.where(d["primary_selected"], d["qwen"], d["clip"]))
    assert len(set(d["image_id"])) == len(rows)
    labels = sorted(set(d["true_breed"]))
    d["groups"] = [np.flatnonzero(d["true_breed"] == lab) for lab in labels]
    d["n"] = len(rows)
    return d


def outcome_counts(x, final):
    return int(((x == 0) & (final == 1)).sum()), int(((x == 1) & (final == 0)).sum())


def matched_random_expected(x, y, k):
    """Exact expectation of accuracy when exactly k of n images are sent to Qwen uniformly at random."""
    n = len(x)
    return float(x.mean() + (k / n) * (y - x).mean())


def matched_random_mc(x, y, k, reps, seed):
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(reps)
    for i in range(reps):
        idx = rng.choice(n, k, replace=False)
        out[i] = (x.sum() + (y[idx] - x[idx]).sum()) / n
    return out


def sign_test_two_sided(a, b):
    """Exact McNemar (binomial sign) test on discordant pairs a vs b."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def stratified_resample(groups, rng):
    return np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
