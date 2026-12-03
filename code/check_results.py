"""Check regenerated primary results against the original recorded findings."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
pilot = json.loads((ROOT / "results/fresh/summary.json").read_text())
expected = json.loads((ROOT / "references/pilot_summary_original.json").read_text())
assert pilot["threshold_logit_margin"] == 3.28125
assert (pilot["calibration_n"], pilot["evaluation_n"], pilot["classes"]) == (111, 222, 37)
for actual, original in zip(pilot["methods"], expected["methods"]):
    assert actual["method"] == original["method"]
    assert actual["correct"] == original["correct"]
    assert actual["calls"] == original["calls"]
    assert math.isclose(actual["accuracy_pct"], original["accuracy_pct"], abs_tol=1e-9)
for actual, original in zip(pilot["paired_stratified_bootstrap_95_ci_pp"], expected["paired_stratified_bootstrap_95_ci_pp"]):
    assert math.isclose(actual, original, abs_tol=1e-8)
follow = json.loads((ROOT / "evidence/results/fresh_740.json").read_text())
original = json.loads((ROOT / "references/followup_summary_original.json").read_text())
assert follow["n"] == 740
assert follow["curve"][3]["calls"] == 383
assert follow["curve"][3]["correct"] == 670
for actual, reference in zip(follow["curve"], original["curve"]):
    for key in ["calls", "correct", "corrections", "damages"]:
        assert actual[key] == reference[key], key
    for key in ["accuracy_pct", "matched_random_expected_pct", "margin_minus_random_pp"]:
        assert math.isclose(actual[key], reference[key], abs_tol=1e-8), key
print("PASS: pilot and follow-up reproduce the recorded counts, accuracies, call budgets and primary pilot interval.")
