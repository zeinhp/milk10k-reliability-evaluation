# Cluster-Bootstrap Correction Summary (Phase 10)

Lesion-clustered paired bootstrap (B=3000, 95% percentile CI; resample lesion_id, each draw keeps all seed-predictions; same draw for both models). Replaces the row-pooled bootstrap (n=5245 rows treated as independent). Verdict = CI excludes zero.

## Macro F1: reliability-aware (Full) vs best baseline

| config | obs delta | old CI | old width | new CI | new width | width x | old verdict | new verdict | changed? |
|---|---|---|---|---|---|---|---|---|---|
| C | -0.0686 | [-0.0939, -0.0424] | 0.0516 | [-0.0939, -0.0424] | 0.0516 | 1.00 | SIGNIFICANT | SIGNIFICANT | no |
| D | -0.0292 | [-0.0540, -0.0048] | 0.0492 | [-0.0561, -0.0024] | 0.0537 | 1.09 | SIGNIFICANT | SIGNIFICANT | no |
| M | +0.0034 | [-0.0075, +0.0143] | 0.0218 | [-0.0082, +0.0147] | 0.0230 | 1.05 | not significant | not significant | no |
| C,D | +0.0034 | [-0.0251, +0.0299] | 0.0549 | [-0.0265, +0.0327] | 0.0592 | 1.08 | not significant | not significant | no |
| C,M | -0.0404 | [-0.0672, -0.0138] | 0.0534 | [-0.0673, -0.0133] | 0.0540 | 1.01 | SIGNIFICANT | SIGNIFICANT | no |
| D,M | -0.0161 | [-0.0415, +0.0098] | 0.0513 | [-0.0438, +0.0107] | 0.0545 | 1.06 | not significant | not significant | no |
| C,D,M | +0.0172 | [-0.0238, +0.0546] | 0.0784 | [-0.0245, +0.0532] | 0.0778 | 0.99 | not significant | not significant | no |

## ECE: reliability-aware (Full) vs best baseline

| config | obs delta | old CI | old width | new CI | new width | width x | old verdict | new verdict | changed? |
|---|---|---|---|---|---|---|---|---|---|
| C | +0.0691 | [+0.0551, +0.0808] | 0.0257 | [+0.0555, +0.0819] | 0.0264 | 1.03 | SIGNIFICANT | SIGNIFICANT | no |
| D | +0.0969 | [+0.0846, +0.1092] | 0.0246 | [+0.0835, +0.1095] | 0.0260 | 1.05 | SIGNIFICANT | SIGNIFICANT | no |
| M | +0.0611 | [+0.0440, +0.0745] | 0.0305 | [+0.0400, +0.0753] | 0.0354 | 1.16 | SIGNIFICANT | SIGNIFICANT | no |
| C,D | +0.0507 | [+0.0376, +0.0626] | 0.0250 | [+0.0378, +0.0622] | 0.0244 | 0.97 | SIGNIFICANT | SIGNIFICANT | no |
| C,M | -0.0442 | [-0.0558, -0.0296] | 0.0262 | [-0.0557, -0.0296] | 0.0261 | 1.00 | SIGNIFICANT | SIGNIFICANT | no |
| D,M | -0.0025 | [-0.0145, +0.0094] | 0.0238 | [-0.0151, +0.0101] | 0.0252 | 1.06 | not significant | not significant | no |
| C,D,M | -0.0036 | [-0.0165, +0.0072] | 0.0237 | [-0.0165, +0.0074] | 0.0239 | 1.01 | not significant | not significant | no |

## Selective prediction: combined (lambda=0.5) minus entropy -- AURC

| config | obs delta | old CI | old width | new CI | new width | width x | old verdict | new verdict | changed? |
|---|---|---|---|---|---|---|---|---|---|
| C,D | +0.0036 | [-0.0016, +0.0083] | 0.0099 | [-0.0023, +0.0090] | 0.0112 | 1.14 | not significant | not significant | no |
| C,M | -0.0036 | [-0.0117, +0.0044] | 0.0161 | [-0.0132, +0.0054] | 0.0186 | 1.16 | not significant | not significant | no |
| D,M | +0.0097 | [+0.0025, +0.0169] | 0.0144 | [+0.0012, +0.0185] | 0.0174 | 1.21 | SIGNIFICANT (combined worse) | SIGNIFICANT (combined worse) | no |
| C,D,M | +0.0061 | [+0.0005, +0.0115] | 0.0110 | [-0.0008, +0.0127] | 0.0135 | 1.23 | SIGNIFICANT (combined worse) | not significant | **YES** |

## Selective prediction: combined minus entropy -- error-detection AUROC

| config | obs delta | old CI | old width | new CI | new width | width x | old verdict | new verdict | changed? |
|---|---|---|---|---|---|---|---|---|---|
| C,D | -0.0149 | [-0.0239, -0.0059] | 0.0181 | [-0.0247, -0.0052] | 0.0196 | 1.08 | SIGNIFICANT (combined worse) | SIGNIFICANT (combined worse) | no |
| C,M | -0.0015 | [-0.0131, +0.0090] | 0.0221 | [-0.0142, +0.0115] | 0.0257 | 1.16 | not significant | not significant | no |
| D,M | -0.0195 | [-0.0306, -0.0079] | 0.0227 | [-0.0325, -0.0064] | 0.0261 | 1.15 | SIGNIFICANT (combined worse) | SIGNIFICANT (combined worse) | no |
| C,D,M | -0.0164 | [-0.0256, -0.0073] | 0.0184 | [-0.0272, -0.0052] | 0.0221 | 1.20 | SIGNIFICANT (combined worse) | SIGNIFICANT (combined worse) | no |
