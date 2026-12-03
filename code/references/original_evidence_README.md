# Expanded RAR evidence / November 19 presentation

## What is new

We added a complete budget sensitivity analysis, a disjoint historical-record audit, and **740 new Qwen inference calls**. The initial 222-image pilot remains intact. Main slides remain eight; four appendix slides are hidden. The presenter script explains the evidence in English with Chinese notes.

- `presentation/RAR_Expanded_Fresh_Nov19.pptx`: current presentation.
- `presentation/Presenter_Script_Expanded_EN_ZH.pdf` and `.txt`: current guide.
- `figures/budget_accuracy.png`: pilot versus fresh follow-up.
- `figures/corrections_and_damage.png`: disjoint margin bands explain the trend.
- `figures/uncertainty.png`: pointwise conditional bootstrap intervals.
- Files ending in `_archive` compare the original pilot with historical outputs.

`run_status.json` records completion. The frozen protocol preserves its original pre-run status for provenance.

## Design and scope

The original 111 calibration images determine every threshold. The original 50% calibration target (threshold 3.28125) stays primary. A supplementary grid covers targets 0%, 10%, 25%, 50%, 75%, 90%, 100%. The 25% target uses threshold 1.796875.

We designed the supplementary analysis after seeing the original pilot. The 740 follow-up IDs and complete budget grid were fixed before follow-up inference. The lower-budget hypothesis arose from the pilot and archival curves. We retained all grid points and did not optimize thresholds from follow-up labels. `followup_hypothesis.json` was written while inference was running, before inspecting its predictions; the sample and grid were already fixed in `extension_protocol.json`.

The 740 follow-up images contain exactly 20/class across 37 classes. They do not overlap the 111 calibration or 222 pilot images. The 2,396 historical records exclude all of those 1,073 images. Together the four disjoint groups account for the original 3,469-image pool. This pool was studied in prior research; neither disjointness nor new inference makes it a pristine external test set.

All fresh calls use the same Qwen2.5-VL-7B checkpoint, deterministic decoding, image processing, five frozen CLIP candidates and parsing rules. CLIP was not rerun. The original demo remains a replay of pilot examples, explicitly labeled N=222. Fresh and historical results are never pooled.

## Fresh 740-image follow-up

| Calibration budget target | Actual calls | Accuracy | Matched random expectation | Corrections / damage |
|---|---:|---:|---:|---:|
| 0% | 0/740 (0.00%) | 90.81% | 90.81% | 0 / 0 |
| 10% | 58/740 (7.84%) | 92.16% | 90.70% | 18 / 8 |
| 25% | 220/740 (29.73%) | 91.62% | 90.41% | 37 / 31 |
| 50% | 383/740 (51.76%) | 90.54% | 90.11% | 40 / 42 |
| 75% | 552/740 (74.59%) | 89.86% | 89.80% | 40 / 47 |
| 90% | 647/740 (87.43%) | 89.59% | 89.63% | 40 / 49 |
| 100% | 740/740 (100.00%) | 89.46% | 89.46% | 40 / 50 |

## Original fresh 222-image pilot

| Calibration budget target | Actual calls | Accuracy | Matched random expectation | Corrections / damage |
|---|---:|---:|---:|---:|
| 0% | 0/222 (0.00%) | 86.94% | 86.94% | 0 / 0 |
| 10% | 17/222 (7.66%) | 89.19% | 87.04% | 7 / 2 |
| 25% | 63/222 (28.38%) | 90.09% | 87.32% | 15 / 8 |
| 50% | 113/222 (50.90%) | 88.29% | 87.62% | 17 / 14 |
| 75% | 167/222 (75.23%) | 88.29% | 87.95% | 17 / 14 |
| 90% | 197/222 (88.74%) | 88.29% | 88.14% | 17 / 14 |
| 100% | 222/222 (100.00%) | 88.29% | 88.29% | 17 / 14 |

## Historical 2,396-image audit

| Calibration budget target | Actual calls | Accuracy | Matched random expectation | Corrections / damage |
|---|---:|---:|---:|---:|
| 0% | 0/2396 (0.00%) | 88.65% | 88.65% | 0 / 0 |
| 10% | 201/2396 (8.39%) | 89.86% | 88.59% | 60 / 31 |
| 25% | 685/2396 (28.59%) | 90.53% | 88.44% | 133 / 88 |
| 50% | 1226/2396 (51.17%) | 88.61% | 88.28% | 138 / 139 |
| 75% | 1791/2396 (74.75%) | 88.06% | 88.12% | 140 / 154 |
| 90% | 2141/2396 (89.36%) | 87.98% | 88.01% | 140 / 156 |
| 100% | 2396/2396 (100.00%) | 87.94% | 87.94% | 140 / 157 |

## Interpreting uncertainty

`results/*_curve.csv` contains matched-random advantages and pointwise 95% intervals. Bootstrap resamples images within each class 10,000 times, holds thresholds fixed, and recomputes the matched random call budget for each resample. These intervals are conditional, are not multiplicity-adjusted, and do not cover model choice, calibration uncertainty or distribution shift. The curve's highest point is not established as universally optimal. Small differences between datasets or model runs cannot be attributed to a single cause.

Call savings refer to required calls under policy replay. We actually ran Qwen on all 962 fresh evaluation images to support fair comparisons. No separate end-to-end speedup was measured. The native PPTX charts round data to four decimal places for portable Excel chart workbooks; exact analysis values remain in JSON/CSV.

## Reproduce from the project root

```bash
python -m pip install -r requirements.txt
python evidence/analyze_evidence.py
python evidence/analyze_extension.py
python -m pip install matplotlib
python evidence/plot_evidence.py
```

Run the extension analysis after the base analysis, which recreates the base summary. Both analyses use bundled records and do not invoke models. Raw new inference is in `evidence/data/fresh_qwen.jsonl`, with input manifest, metadata and log alongside it. `run_fresh_extension.py` is the exact server runner; the helper is at the project root. Full GPU reruns require the recorded model checkpoint and original dataset images; relocate image paths and use `PYTHONPATH=.` when running from the project root. Preserve original logs and write new outputs to a different filename.

## Credits

RAR: Liu et al., arXiv:2403.13805v2. Oxford-IIIT Pet Dataset. Qwen2.5-VL team. Original CLIP/cache and reranking helper: the user's existing research project. Presentation design: supplied monochrome template. The original paper's results remain attributed and separate from team measurements.
