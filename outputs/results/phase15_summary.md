# Phase 15 - disagreement-based rejection under contradiction (frozen protocol)

Threshold: 80th percentile of the score on clean inputs of the same seed (80% of clean retained); outcome: macro F1 of retained swapped inputs, Full stage, C+D,M, pooled over 5 seeds; lesion-clustered paired bootstrap (B=3000), thresholds recomputed per resample.

| swap | type | F1 clean (all) | F1 swapped (all) | retention swapped (ent / dis / comb) | F1 retained swapped (ent / dis / comb) | dis - ent [95% CI] | comb - ent [95% CI] |
|---|---|---|---|---|---|---|---|
| C | same_class | 0.477 | 0.512 | 0.78 / 0.69 / 0.73 | 0.611 / 0.423 / 0.583 | -0.188 [-0.227, -0.120] | -0.028 [-0.066, +0.021] |
| C | cross_class | 0.477 | 0.364 | 0.60 / 0.33 / 0.38 | 0.418 / 0.245 / 0.302 | -0.172 [-0.220, -0.110] | -0.115 [-0.170, -0.070] |
| D | same_class | 0.477 | 0.527 | 0.78 / 0.70 / 0.74 | 0.608 / 0.431 / 0.572 | -0.178 [-0.221, -0.135] | -0.036 [-0.087, +0.004] |
| D | cross_class | 0.477 | 0.118 | 0.51 / 0.31 / 0.33 | 0.125 / 0.160 / 0.149 | +0.035 [+0.017, +0.055] | +0.024 [+0.010, +0.045] |
| M | same_class | 0.477 | 0.479 | 0.80 / 0.76 / 0.78 | 0.547 / 0.381 / 0.508 | -0.167 [-0.207, -0.127] | -0.039 [-0.080, -0.006] |
| M | cross_class | 0.477 | 0.463 | 0.77 / 0.58 / 0.67 | 0.522 / 0.331 / 0.483 | -0.191 [-0.233, -0.141] | -0.039 [-0.081, -0.003] |