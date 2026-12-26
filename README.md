# MILK10k reliability evaluation

Code, frozen data splits, predictions and result tables for a paired-testing evaluation of
reliability-aware multimodal fusion on MILK10k (clinical photograph **C**, dermoscopy **D**, metadata **M**),
under missing and contradictory inputs.

**Not included:** the MILK10k images (third-party, see [Data](#data)), model checkpoints (size) and
training logs. Every reported table can be checked from the stored predictions without a GPU.

## Contents

| Path | Content |
|---|---|
| `src/` | Training, evaluation and statistical analysis code |
| `configs/` | Default config and two GTX 1080 variants |
| `splits/` | Frozen train/validation/test splits, seeds 0 to 4 |
| `outputs/results/` | Predictions, risk scores, test results, summaries and figures |
| `scripts/` | Launchers as used, plus figure and exploratory-analysis scripts |
| `RESEARCH_PROTOCOL.md` | Original protocol; it states that it was frozen before training |
| `ADDITIONAL_RESEARCH_PROTOCOL.md` | Addenda for the later analysis phases |
| `LICENSE`, `DATA_LICENSE.md` | MIT for code; CC BY-NC 4.0 for files derived from MILK10k |

## From paper element to file

Files are in `outputs/results/` unless stated otherwise.

| Paper element | File |
|---|---|
| Reliability-aware results by configuration | `evaluate_reliability_aware_sweep_combined.csv`, `reliability_full_agg_by_config.csv` |
| Baseline results by configuration | `evaluate_baselines_sweep.csv`, `baseline_agg_by_family_config.csv` |
| Macro F1 paired tests | `significance_test_baseline_vs_reliability_clustered.csv` |
| ECE paired tests | `significance_test_ece_baseline_vs_reliability_clustered.csv` |
| ECE against every baseline family (exploratory) | `exploratory_ece_lesion_bootstrap/comparisons.csv` |
| Disagreement versus entropy | `significance_test_disagreement_vs_entropy_clustered.csv` |
| Contradictory-evidence damage, A1 versus Full | `significance_test_stress_contradiction.csv` |
| Weight sweep figure | `lambda_sweep.png`, `sweep_lambda_curves.csv`, `sweep_lambda_test.csv` |
| Contradiction detection (suppl.) | `phase14a_detection.csv` |
| Baseline damage under contradiction (suppl.) | `phase14b_baseline_damage.csv` |
| Weight selected on validation data (suppl.) | `phase14c_lambda_val.csv` |
| Rejection under contradiction (suppl.) | `phase15_rejection.csv` |
| Stress-test point estimates (suppl.) | `stress_test_contradiction_all_stages_combined.csv` |
| Subgroups (suppl.) | `subgroup_analysis_full_stage.csv` |
| Reliability diagrams (suppl.) | `reliability_diagrams.png` |
| Confusion matrix (suppl.) | `confusion_matrix_cdm.png` |

**Superseded files, kept for the record.** The `significance_test_*` files without `_clustered`, and
`significance_test_summary.md`, resampled rows instead of lesions. The change is documented in
`cluster_bootstrap_correction_summary.md`. Use the `_clustered` files. The phase summaries (`*.md`) are
working notes written during the project; where they differ from the CSV files, the CSV files are correct.

## Reproduce the statistics (no GPU, no images)

```
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd src
python bootstrap_ci_clustered.py --B 3000   # macro F1, ECE, disagreement versus entropy
python phase9_stress_significance.py        # contradictory evidence, A1 versus Full
python sweep_lambda.py                      # weight sweep
python phase14_analysis.py                  # detection, baseline damage, weight selection
python phase15_analysis.py                  # rejection under contradiction
cd ..
python scripts/exploratory_ece_cluster_bootstrap.py
python scripts/make_reliability_diagrams.py
```

These commands overwrite files in `outputs/results/`. Work on a copy if you want to compare.

## Train and evaluate from scratch (GPU and images needed)

1. Download MILK10k and unpack it as `MILK10k_extracted/` next to this folder, or change `data.data_root`
   in `configs/`.
2. Use the shipped `splits/`. They are the frozen splits behind the reported results;
   `src/make_splits.py` shows how they were made.
3. `cd src && python run_all.py --group gpu0_1080 --dry_run` prints the exact commands of a group. Remove
   `--dry_run` to train. The groups are explained at the top of `src/run_all.py`.
4. Evaluate with `evaluate_baselines.py`, `evaluate.py`, `save_predictions*.py` and `stress_test*.py`.

### Training configuration

AdamW, learning rate 3e-4, weight decay 1e-4, at most 60 epochs, early stopping after 10 epochs without a
better validation macro F1. The checkpoint with the best validation macro F1 is used.

| Runs | Number | Config | Batch size |
|---|---|---|---|
| Unimodal | 15 | `config.yaml` | 32 |
| Conventional multimodal | 60 | `config_gpu1080_baseline.yaml` | 16 |
| Reliability-aware | 30 | `config_gpu1080_reliability.yaml` | 16 |

## Known limitations

Read these before reusing the code or the results. They describe the code as it was used; nothing was
changed afterwards.

1. **Dropped modalities are not excluded during training.** Modality dropout replaces a dropped image with
   zeros and dropped metadata with "missing" tokens, but the training loop still passes all three
   modalities to the fusion. The placeholders receive a fusion weight and enter the auxiliary
   classification loss. At evaluation, missing modalities are skipped and the weights are renormalised.
   The reliability-aware model is therefore evaluated on incomplete inputs in a way it did not see in
   training. The effect on the results was not measured.
2. **Batch size differs between families.** Unimodal baselines used 32, all multimodal models 16, with the
   same learning rate. Comparisons with unimodal baselines are confounded by this.
3. **Stages A1 to Full are not component ablations.** `src/train.py` only reads the
   `reliability_weighting` flag, which sets the weight of the reliability loss (0 for A1). Modality dropout
   is always on, and the disagreement, calibration and abstention flags are not used in training. Stages
   A2 to Full were trained identically apart from the label.
4. **The training loss has three terms:** main classification loss, auxiliary per-modality classification
   loss (weight 1.0) and reliability loss (weight 0.5, or 0 for A1).
5. **`warmup_epochs` in the configs is not used** by the training code.
6. **Splits are made per lesion.** No patient identifier was available, so patient-level separation could
   not be checked. Test sets of different seeds overlap: 5,245 test rows cover 3,506 unique lesions.
7. **Risk scores are scaled within the split being scored,** so they are not ready for use on single cases.
8. **Protocol timing** rests on the protocol documents themselves, not on an external registration.
9. **Exploratory analyses are labelled as such:** `sweep_lambda*`, `phase15_supp_posthoc.py` and
   `exploratory_ece_*`.

## Data

MILK10k: MILK study team, ISIC Archive, 2025, https://doi.org/10.34970/648456, licensed CC BY-NC.
This repository contains only derived files; see `DATA_LICENSE.md`.

**Research use only.** This is not a medical device and must not be used for diagnosis.
