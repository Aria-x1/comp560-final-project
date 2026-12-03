| Cohort | Method | Correct | Acc. (%) | Qwen calls | Corr. | Harm | Net | p vs CLIP |
|---|---|---|---|---|---|---|---|---|
| Pilot (N=222) | CLIP only | 193/222 | 86.94 | 0 (0.0%) | 0 | 0 | +0 |  |
| Pilot (N=222) | Always Qwen | 196/222 | 88.29 | 222 (100.0%) | 17 | 14 | +3 | 0.72 |
| Pilot (N=222) | Margin routing (t=3.28125) | 196/222 | 88.29 | 113 (50.9%) | 17 | 14 | +3 | 0.72 |
| Pilot (N=222) | Matched random (expected) | 194.5/222 | 87.62 | 113 (50.9%) | 8.7 | 7.1 | +1.5 |  |
| Pilot (N=222) | Margin − random | | +0.66 pp, 95% CI [-1.18, +2.54] | | | | | |
| Follow-up (N=740) | CLIP only | 672/740 | 90.81 | 0 (0.0%) | 0 | 0 | +0 |  |
| Follow-up (N=740) | Always Qwen | 662/740 | 89.46 | 740 (100.0%) | 40 | 50 | -10 | 0.34 |
| Follow-up (N=740) | Margin routing (t=3.28125) | 670/740 | 90.54 | 383 (51.8%) | 40 | 42 | -2 | 0.91 |
| Follow-up (N=740) | Matched random (expected) | 666.8/740 | 90.11 | 383 (51.8%) | 20.7 | 25.9 | -5.2 |  |
| Follow-up (N=740) | Margin − random | | +0.43 pp, 95% CI [-0.68, +1.52] | | | | | |
