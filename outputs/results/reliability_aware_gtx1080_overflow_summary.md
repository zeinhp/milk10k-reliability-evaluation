# Reliability-Aware Training Summary (2x GTX 1080)

Written 18 August 2026, after both GTX 1080 cards had finished the 30 reliability-aware runs
(15 runs each, seeds 0-4 x nominal stages A1/A2/A3/A4/A5/Full). Translated from Indonesian and condensed for the
public release; all numbers are unchanged.

## Method notes
- All 30 runs were trained on GTX 1080 cards, NOT on the A4000, with
  `configs/config_gpu1080_reliability.yaml` (batch_size=16, not 32 as in the default config.yaml).
- If the A4000 later reached the same (seed, stage), train.py would skip it, so the final numbers for
  these runs come from batch_size=16. This has to be stated in the paper's limitations.
- All values are **validation macro F1 with all modalities present (C,D,M)**, NOT an evaluation under
  missing or contradictory modalities.

## Full table (30 runs)

| Seed | A1 | A2 | A3 | A4 | A5 | Full |
|---|---|---|---|---|---|---|
| 0 | 0.5279 | 0.5016 | 0.5396 | 0.5109 | 0.5957 | 0.5549 |
| 1 | 0.4823 | 0.4702 | 0.5002 | 0.4732 | 0.4917 | 0.4768 |
| 2 | 0.5075 | 0.4979 | 0.4923 | 0.4911 | 0.4427 | 0.5093 |
| 3 | 0.4623 | 0.4968 | 0.4749 | 0.4343 | 0.4813 | 0.4332 |
| 4 | 0.5050 | 0.5485 | 0.5226 | 0.5308 | 0.5288 | 0.5254 |

## Mean per stage (n=5 seeds)

| Stage | Mean | SD | Min | Max |
|---|---|---|---|---|
| A1 (baseline) | 0.4970 | 0.0252 | 0.4623 | 0.5279 |
| A2 (+reliability weighting) | 0.5030 | 0.0283 | 0.4702 | 0.5485 |
| A3 (+modality dropout) | 0.5059 | 0.0255 | 0.4749 | 0.5396 |
| A4 (+disagreement) | 0.4881 | 0.0370 | 0.4343 | 0.5308 |
| A5 (+calibration) | 0.5080 | 0.0578 | 0.4427 | 0.5957 |
| Full (+abstention) | 0.4999 | 0.0468 | 0.4332 | 0.5549 |

Overall (30 runs): mean = 0.5003, SD = 0.0358.

## Comparison with baselines (Phase 3 unimodal, Phase 4 naive_concat CD)

| Baseline | Mean F1 |
|---|---|
| Unimodal D (dermoscopy only) | 0.502 |
| Unimodal C (clinical only) | 0.410 |
| Unimodal M (metadata only) | 0.183 |
| naive_concat C,D | ~0.489 |
| **reliability_aware (all stages, overall)** | **0.500** |

## Observations made at the time

These are working notes. The stage labels are not component ablations (see README), so differences
between A2 and Full reflect training randomness, not added components.

1. A1 to A3 rises slightly (0.497 to 0.506), A4 drops (0.488), and A5/Full vary far more between seeds
   (SD 0.058 and 0.047, against 0.025 for A1). There is no clean monotonic trend.
2. With all modalities present, the reliability-aware model (mean 0.500) is about EQUAL to unimodal D
   (0.502) and slightly above naive_concat CD (~0.489). There is no large raw-F1 advantage.
3. Outliers: seed 2/A5 (F1=0.4427, early stop at epoch 9, against 15-40 epochs for other runs) and
   seed 3/Full (F1=0.4332, early stop at epoch 13). Other seeds of the same stages look normal.
4. A5 has the highest between-seed variance of all stages (SD 0.058).

## Source files

- Training logs and checkpoints are not included in this repository.
- Raw table: `reliability_aware_gtx1080_overflow_summary.csv`
