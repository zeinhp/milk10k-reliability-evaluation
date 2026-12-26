# Phase 14 follow-up analyses (frozen protocol)

## 14a - detection of contradictory evidence (swapped vs unswapped, AUROC, Full stage, C+D,M)

| swap | type | AUROC entropy [95% CI] | AUROC disagreement [95% CI] | AUROC combined | dis-ent [95% CI] |
|---|---|---|---|---|---|
| C | same_class | 0.513 [0.508, 0.519] | 0.567 [0.561, 0.574] | 0.544 | +0.054 [+0.048, +0.061] |
| C | cross_class | 0.670 [0.663, 0.677] | 0.791 [0.784, 0.799] | 0.775 | +0.121 [+0.114, +0.129] |
| D | same_class | 0.515 [0.506, 0.525] | 0.563 [0.556, 0.569] | 0.544 | +0.047 [+0.037, +0.058] |
| D | cross_class | 0.717 [0.706, 0.728] | 0.804 [0.795, 0.812] | 0.805 | +0.087 [+0.077, +0.097] |
| M | same_class | 0.502 [0.499, 0.504] | 0.527 [0.520, 0.534] | 0.517 | +0.025 [+0.019, +0.031] |
| M | cross_class | 0.529 [0.526, 0.532] | 0.648 [0.640, 0.656] | 0.610 | +0.119 [+0.112, +0.126] |

Primary (D cross_class): (a) disagreement AUROC CI lower bound > 0.5: **True** (lower=0.795); (b) dis-ent > 0: **True** (lower=+0.077). => signal present, not exploited.

## 14b - macro-F1 damage under contradiction, Full vs baselines (C+D,M)

| swap | type | baseline | damage Full | damage baseline | Full - baseline [95% CI] | verdict |
|---|---|---|---|---|---|---|
| C | same_class | naive_concat | +0.035 | +0.008 | +0.026 [-0.002, +0.053] | not significant |
| C | same_class | late_fusion | +0.035 | -0.009 | +0.044 [+0.014, +0.074] | SIGNIFICANT (Full more robust) |
| C | same_class | gated_fusion | +0.035 | -0.024 | +0.059 [+0.022, +0.102] | SIGNIFICANT (Full more robust) |
| C | cross_class | naive_concat | -0.114 | -0.071 | -0.043 [-0.068, -0.017] | SIGNIFICANT (Full more vulnerable) |
| C | cross_class | late_fusion | -0.114 | -0.041 | -0.073 [-0.101, -0.045] | SIGNIFICANT (Full more vulnerable) |
| C | cross_class | gated_fusion | -0.114 | -0.047 | -0.066 [-0.103, -0.023] | SIGNIFICANT (Full more vulnerable) |
| D | same_class | naive_concat | +0.050 | -0.005 | +0.055 [+0.017, +0.092] | SIGNIFICANT (Full more robust) |
| D | same_class | late_fusion | +0.050 | -0.004 | +0.054 [+0.015, +0.095] | SIGNIFICANT (Full more robust) |
| D | same_class | gated_fusion | +0.050 | -0.009 | +0.059 [+0.013, +0.109] | SIGNIFICANT (Full more robust) |
| D | cross_class | naive_concat | -0.359 | -0.349 | -0.010 [-0.038, +0.019] | not significant |
| D | cross_class | late_fusion | -0.359 | -0.190 | -0.169 [-0.199, -0.137] | SIGNIFICANT (Full more vulnerable) |
| D | cross_class | gated_fusion | -0.359 | -0.403 | +0.044 [+0.007, +0.086] | SIGNIFICANT (Full more robust) |
| M | same_class | naive_concat | +0.002 | -0.007 | +0.009 [-0.018, +0.035] | not significant |
| M | same_class | late_fusion | +0.002 | -0.000 | +0.002 [-0.021, +0.026] | not significant |
| M | same_class | gated_fusion | +0.002 | -0.015 | +0.017 [-0.022, +0.060] | not significant |
| M | cross_class | naive_concat | -0.015 | -0.024 | +0.010 [-0.023, +0.036] | not significant |
| M | cross_class | late_fusion | -0.015 | -0.036 | +0.021 [-0.010, +0.048] | not significant |
| M | cross_class | gated_fusion | -0.015 | -0.053 | +0.039 [-0.002, +0.071] | not significant |

## 14c - lambda selected on validation, applied once to test

| config | lam_val (AURC) | dAURC vs lam=1 [95% CI] | verdict | dAURC vs 0.5 [95% CI] | lam_val (AUROC) | dAUROC vs 1 [95% CI] | verdict | dAUROC vs 0.5 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| C,D | 0.7 | -0.0023 [-0.0068, +0.0019] | not confirmed | -0.0058 [-0.0074, -0.0042] | 0.7 | +0.0011 [-0.0051, +0.0072] | not confirmed | +0.0160 [+0.0119, +0.0200] |
| C,M | 0.7 | -0.0117 [-0.0184, -0.0054] | CONFIRMED | -0.0080 [-0.0117, -0.0044] | 0.7 | +0.0137 [+0.0068, +0.0207] | CONFIRMED | +0.0152 [+0.0089, +0.0214] |
| D,M | 0.9 | -0.0064 [-0.0102, -0.0030] | CONFIRMED | -0.0161 [-0.0222, -0.0102] | 0.8 | +0.0100 [+0.0050, +0.0150] | CONFIRMED | +0.0295 [+0.0209, +0.0379] |
| C,D,M | 0.8 | -0.0044 [-0.0085, -0.0006] | CONFIRMED | -0.0105 [-0.0142, -0.0069] | 0.7 | +0.0025 [-0.0037, +0.0089] | not confirmed | +0.0189 [+0.0141, +0.0238] |