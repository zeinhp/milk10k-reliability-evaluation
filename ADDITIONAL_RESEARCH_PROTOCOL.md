# Additional Research Protocol (Phases 9-12) — Addendum to RESEARCH_PROTOCOL.md

> Editorial note for the public release: references to the original protocol file name, the local path
> of the manuscript and the journal first considered were neutralised. No protocol decision, analysis
> definition or criterion was changed.

This file is a frozen addendum to `RESEARCH_PROTOCOL.md`, written **before** any of Phases 9-12 are executed,
for the same reason the original protocol was frozen before Phase 3: to prevent post-hoc
rationalization of whichever results happen to come out. Follow it exactly unless the user
explicitly changes a decision below. Do not re-litigate decisions already made here.

Context: the main paper (the manuscript)
currently reports three negative-result axes (macro F1, ECE, disagreement-vs-entropy selective
prediction), all tested with paired bootstrap resampling pooled across 5 seeds. Two gaps were
identified after the paper was otherwise complete:

1. The paper's title promises evaluation "under Missing **and Contradictory** Evidence," but the
   contradictory-evidence stress test (already run, Phase 6 of the original protocol) is not
   reported anywhere in the current manuscript.
2. The existing paired bootstrap tests pool 5 seeds x 1,049 test lesions = 5,245 rows and resample
   rows independently, but the 5 predictions for a given lesion (one per seed) are correlated, not
   independent draws. This is pseudo-replication: it can make confidence intervals artificially
   narrow and overstate significance — a problem of exactly the kind this paper's own thesis warns
   against in prior literature.

Phases 9-12 close these gaps using data and scripts that already exist (no new GPU training
required for Phases 9-11; Phase 12 is a reanalysis, also no training required). Phase 13
(optional, GPU required) is explicitly deferred and out of scope for the current submission round.

## Execution order (do not skip ahead)

Phase 10 (bootstrap correction) must run **before** Phase 9's stress-test significance test is
finalized, so that Phase 9 is tested with the corrected, lesion-clustered method from the start
rather than redone twice. Order: **Phase 10 -> Phase 9 -> Phase 11 -> Phase 12**.

## Phase 10 — Cluster-Bootstrap Correction (fix pseudo-replication)

**Problem.** `significance_test_baseline_vs_reliability.csv`,
`significance_test_ece_baseline_vs_reliability.csv`, and
`significance_test_disagreement_vs_entropy.csv` were computed by pooling all 5 seeds' predictions
per modality_config into one flat table and resampling individual rows with replacement. A lesion
that appears in the test split appears once per seed (5 times total); its 5 predictions are not
independent (same lesion, same frozen split, only the model's stochastic training differs). Treating
them as 5,245 independent draws understates the true sampling variance.

**Decision (frozen now, before rerunning):** switch to **cluster bootstrap resampling by lesion
ID**. Each bootstrap iteration resamples `lesion_id` values (not row indices) with replacement from
the set of unique test lesions; each selected lesion contributes all of its available
seed-predictions to that iteration's pooled sample (so a lesion drawn twice contributes its
predictions twice, preserving the within-lesion correlation structure instead of pretending it
away). Everything else about the procedure (3,000 resamples, 95% CI, same-indices-for-both-models
pairing, significance = CI excludes zero) stays identical to the existing method, so the only thing
that changes is what is independent in the resample.

**Decision on reporting:** the cluster-bootstrap results **replace** the existing row-pooled
results as the paper's primary reported numbers in Tables V, VI, and VII — regardless of whether
the corrected CIs widen enough to flip any verdict from significant to not-significant, or stay the
same. Do not report both versions side by side and do not choose which to lead with after seeing
which one tells a "better" story; that would be the exact post-hoc cherry-picking this protocol
exists to prevent. If any verdict flips, say so explicitly in the paper as a methodological
correction, not silently.

**Implementation.** No GPU needed. Reuses `predictions_baselines.csv`,
`predictions_full_stage_gpu0.csv`, `predictions_full_stage_gpu1.csv`, and
`risk_scores_full_stage.csv`, all already in `outputs/results/`. Modify `src/bootstrap_ci.py` (or
add a new `src/bootstrap_ci_clustered.py` if preserving the old script's behavior for audit purposes
is useful) to resample on unique `lesion_id` rather than row index. Output new CSVs:
`significance_test_baseline_vs_reliability_clustered.csv`,
`significance_test_ece_baseline_vs_reliability_clustered.csv`,
`significance_test_disagreement_vs_entropy_clustered.csv`.

**Done when:** all three CSVs exist, a short markdown summary (`cluster_bootstrap_correction_summary.md`)
states old vs. new CI width and any verdict changes per configuration, and Tables V/VI/VII plus the
surrounding prose in the manuscript are updated to the clustered numbers.

## Phase 9 — Report the Contradictory-Evidence Stress Test

**Status:** experiment already run (original protocol's controlled contradictory-evidence stress
test). Raw data: `stress_test_contradiction_all_stages_combined.csv` (180 rows: 5 seeds x 6
ablation stages x 3 swap targets {C, D, M} x 2 swap types {same_class, cross_class}). Point-estimate
summary already exists in `stress_test_ablation_summary.md`. None of this currently appears in
the manuscript.

**Headline point-estimate finding (to be confirmed with significance testing, not assumed):**
swapping the dermoscopy image for one from a different diagnosis class (D cross-class) damages
macro F1 by approximately -0.33 to -0.35 at every one of the 6 cumulative ablation stages (A1
through Full), including the Full stage where reliability weighting, modality dropout,
disagreement-aware fusion, calibration, and abstention are all simultaneously active. Clinical
close-up (C) cross-class swaps show smaller, noisier damage (-0.09 to -0.13); metadata (M)
cross-class swaps show minimal damage (-0.01 to -0.04). Same-class swaps (identity/context
inconsistency at constant diagnosis) show small or positive deltas throughout, consistent with
these being a different, milder failure mode than genuine diagnostic contradiction.

**Decision: this result must be bootstrap-tested, not reported as a bare mean-across-5-seeds
delta.** Reporting this as a point estimate only, in a paper whose central thesis is that
point-estimate-only reporting risks overclaiming, would be self-undermining and would not survive
review. Specifically: for the D cross-class condition, test whether the A1-stage damage is
significantly different from the Full-stage damage (i.e., whether the 5 added components — A2
through Full — significantly change how much a contradictory dermoscopy image hurts performance).
Use the same lesion-clustered paired bootstrap from Phase 10 (pair A1 and Full per-lesion
predictions under the same resample draws). State the pre-registered interpretation before running
it: if the 95% CI for (Full damage − A1 damage) excludes zero, the reliability mechanism changes
vulnerability to contradiction (direction depends on sign); if it includes zero, the mechanism
provides no significant protection, consistent with the flat point estimates already observed.

**Implementation.** No GPU needed; reuses existing stress-test CSVs plus `src/bootstrap_ci.py`
(clustered version from Phase 10). Add one new significance table:
`significance_test_stress_contradiction.csv` (rows: swap_modality x swap_type, columns: A1 damage,
Full damage, delta, 95% CI, verdict).

**Paper integration.** Add a new Results subsection ("Robustness to Contradictory Evidence") after
the existing selective-prediction subsection, with a new table (point estimates across all 6
stages, matching `stress_test_ablation_summary.md`'s table) and the new significance test. Add a
corresponding paragraph to the Discussion's "Why the Novelty Claim Is Not Supported" enumerate list
(a 4th item) and update the Abstract/Highlights/Conclusion to mention this as a fourth tested axis
alongside F1, ECE, and disagreement-vs-entropy — this closes the title/content mismatch. Cite the
mechanistic explanation already drafted in `stress_test_ablation_summary.md` (modality dropout and
reliability weighting are trained against *missing* modalities, availability=0, not *actively
wrong-but-present* modalities, availability=1; there is no training signal telling the model "this
input is present but untrustworthy") as a candidate explanation, clearly labeled as a plausible
explanation rather than something this experiment directly tests.

**Done when:** the new table, significance test, Results subsection, Discussion paragraph, and
updated Abstract/Highlights/Conclusion are in the manuscript and it compiles cleanly.

## Phase 11 — Subgroup Analysis Reporting

**Status:** experiment already run. Raw data: `subgroup_analysis_full_stage.csv`, summarized in
`subgroup_analysis_full_stage_summary.md` (sex, age_band, skin_tone_class; macro F1, sensitivity,
ECE, error rate per group, Full stage, C+D+M config, averaged across 5 seeds). Not currently in the
paper.

**Decision: report descriptively, do not compute per-subgroup significance tests.** Several
subgroups have very small n (e.g., age_band "unknown" n=5, skin_tone_class "1" n=23), too small for
a bootstrap CI on that subgroup alone to be trustworthy even with clustering. Per the original
protocol's own instruction, label this "subgroup performance and calibration analysis," never claim
"fair AI," and do not imply a formal fairness audit. State this limitation explicitly in the table
caption (which groups have small n and should be read with that caveat).

**Paper integration.** Add one compact table to a new short Results subsection ("Subgroup
Performance") or to the Limitations discussion, whichever keeps the paper's length and focus
intact — prefer Limitations if space is a concern, since this is disclosure rather than a primary
finding. Do not expand scope beyond what is already computed (no new subgroup variables, no new
statistical tests) without a separate decision.

**Done when:** the subgroup table is in the manuscript with the small-n caveat stated, and it
compiles cleanly.

## Phase 12 — Risk-Score Mixing Weight (lambda) Sweep

**Motivation.** The paper currently reports that combining disagreement with entropy
(lambda = 0.5) never significantly improves, and is often significantly worse than, entropy alone
for selective prediction. This is flagged in the paper's own Limitations as conditional on one
operating point. This phase tests whether that conclusion is robust across lambda, not just true at
0.5.

**Decision (frozen now):** sweep lambda over a fixed pre-registered grid
`{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}` (lambda=0 is pure disagreement, lambda=1
is pure entropy, already computed). For each lambda and each of the 4 multimodal configurations
(C+D, C+M, D+M, C+D+M), recompute the combined risk score from the already-saved per-lesion entropy
and disagreement values in `risk_scores_full_stage.csv`, then compute AURC and error-detection
AUROC. Report this as a curve (AURC / error-AUROC vs. lambda) per configuration, not as a new table
of 11 x 4 significance tests — running 44 additional significance tests without a multiple-comparison
correction would itself risk the overclaiming problem this paper argues against. Only the already
-planned single point of interest (does any lambda achieve a significant improvement over
lambda=1, i.e., entropy alone?) gets a paired bootstrap significance test, using the lesion-clustered
method from Phase 10; report that as a single additional row per configuration, not per lambda
value.

**Implementation.** No GPU needed. Pure post-hoc computation from existing
`risk_scores_full_stage.csv`. Add `src/sweep_lambda.py` (or extend `bootstrap_ci.py`).

**Paper integration.** Add one figure (4 small panels, one per multimodal config, AURC and
error-AUROC vs. lambda) to the Discussion or an appendix, with one sentence stating whether any
lambda value achieves significant improvement over entropy alone at the single pre-registered
significance-tested comparison point. Update the corresponding Limitations bullet to report the
finding instead of flagging it as untested.

**Done when:** the figure, the one significance test per configuration, and the updated Limitations
paragraph are in the manuscript and it compiles cleanly.

## Phase 13 — Deferred, Out of Scope for This Round (requires GPU/retraining)

Explicitly **not** part of this addendum; listed here only so they are not silently dropped from
the research record. Do not start either without a separate, explicitly frozen protocol decision,
since both require new training runs:

1. Larger training budget for the single-checkpoint, multi-configuration reliability-aware model,
   to test whether the training-budget-fairness concern in the current Limitations section explains
   the single-/partial-modality regressions.
2. Alternative cross-modal disagreement formulations (e.g., latent-representation divergence rather
   than output-softmax Jensen-Shannon divergence), to test whether Phase 12's finding (if negative)
   is a property of the disagreement signal's current formulation rather than of disagreement as a
   concept.

## Statistical Analysis (applies to all of Phases 9-12)

Lesion-clustered paired bootstrap (B=3,000), 95% CI, significance = CI excludes zero — same
standard as the rest of the paper (post-Phase-10 correction). Report CIs, not p-values alone, per
the original protocol's own Statistical Analysis section. Do not introduce a different testing
procedure for any one phase without updating this document first.

---

# Phase 14 Addendum (frozen 2026-10-13, BEFORE any Phase 14 code is run)

Added after Phases 9-12 were completed, to close gaps those phases exposed. All three sub-phases are
**inference-only** (existing checkpoints, no training). They are frozen now, before execution, for the
same reason as the rest of this document: to prevent post-hoc selection. Every result of 14a-14c is
reported in the paper whatever it shows; none may be dropped, re-specified, or replaced after seeing
output. No further experiments may be added to this round without a new frozen decision.

Statistical standard (unchanged): lesion-clustered paired bootstrap, B=3,000, 95% percentile CI,
significant = CI excludes zero (or excludes 0.5 for an AUROC against chance). Seeds 0-4, test split,
Full-stage reliability-aware checkpoint unless stated, C+D,M configuration for 14a/14b.

Note on A1 (carried from Phase 9, to be stated in the paper): for stage A1, `lambda_reliability = 0`
so the reliability estimator is untrained, but the forward pass still applies the (near-uniform,
bounded) weights exp(r_m); A1 is therefore "no trained reliability signal", not literally uniform
averaging. Training and inference use the same forward, so there is no train/test mismatch.

## Phase 14a — Does disagreement detect contradictory evidence?

**Question.** Phase 9 showed the model is fooled by a contradictory dermoscopy image. Does its
cross-modal disagreement (or entropy) at least *flag* that input as suspicious, i.e. is the signal
present but unused, or absent?

**Design.** Same swap pairs as Phase 9 (pairing_seed = seed). For every test lesion, compute entropy,
disagreement (mean pairwise Jensen-Shannon divergence of the per-modality auxiliary probabilities), and
the combined score (lambda = 0.5, raw un-normalised components min-max-normalised per seed over the union
of swapped and unswapped rows) under (i) no swap and (ii) each of the 6 swap conditions (C/D/M x same_class/
cross_class). Detection task: swapped (positive) vs unswapped (negative) version of the same lesion;
metric = AUROC of the score.

**Pre-registered primary comparison:** D cross_class, Full stage. (a) Is disagreement AUROC > 0.5
(CI lower bound > 0.5)? (b) Is disagreement AUROC - entropy AUROC > 0 (paired, clustered)?
**Pre-registered interpretation:** if (a) and (b) both hold, the disagreement signal detects contradiction
better than entropy yet the model does not act on it ("signal present, not exploited"); if (a) holds but
not (b), disagreement detects contradiction no better than entropy; if (a) fails, the mechanism does not
detect contradiction at all. The other five conditions are secondary: reported with CIs, no
multiplicity-corrected claims.

## Phase 14b — Do the conventional baselines also fail under contradiction?

**Question.** Phase 9 compared Full with A1 only. Is a ~0.35 macro-F1 loss from a contradictory D image
specific to the reliability-aware model or shared by the conventional baselines?

**Design.** Baseline families naive_concat, late_fusion, gated_fusion at C+D,M (checkpoints
`<family>_CDM_seed{0-4}_best.pt`), same swap pairs and conditions as Phase 9, damage = macro F1 under swap
minus macro F1 with no swap, same checkpoint, pooled over 5 seeds. Comparison: damage(Full) -
damage(baseline), clustered paired bootstrap.

**Pre-registered primary comparison:** D cross_class, Full vs each of the 3 baselines (3 tests, reported
individually). **Pre-registered interpretation:** CI excludes zero with Full less negative -> Full more
robust than that baseline; CI excludes zero with Full more negative -> Full less robust; CI includes zero
-> no detectable difference (the vulnerability is shared). Other conditions are secondary/descriptive.

## Phase 14c — Confirmatory selection of lambda on the validation split

**Question.** Phase 12's gain at lambda ~ 0.7-0.9 was selected on the test lesions it was evaluated on
(optimistic). Does a lambda chosen on the validation split reproduce the gain on test?

**Design.** Run `save_risk_scores.py --split val` (Full stage, the 4 multimodal configs, 5 seeds). For each
configuration, lambda_val = argmin pooled validation AURC over the Phase 12 grid {0.0,...,1.0}
(and, separately, lambda_val_auroc = argmax pooled validation error-detection AUROC); components min-max
normalised per seed within each split, as in Phase 12. Apply lambda_val to the test split once.

**Pre-registered primary comparison (per configuration):** test AURC(lambda_val) - test AURC(lambda=1),
clustered paired bootstrap; 4 tests, all reported. Secondary: the same difference against lambda = 0.5, and
the error-AUROC analogue with lambda_val_auroc. **Pre-registered interpretation:** CI excludes zero with a
negative AURC difference (positive AUROC difference) -> the low-disagreement-weight gain is confirmed
out-of-sample at that configuration; CI includes zero -> not confirmed. Report lambda_val per configuration.

## Reporting

One new Results subsection ("Follow-up Analyses") or an appendix, whichever keeps the paper's length and
focus intact, covering 14a-14c with all frozen comparisons; the Discussion/Abstract/Conclusion statements
about contradiction and lambda are updated to whatever the results show.


# Phase 15 Addendum (frozen 2026-10-13, BEFORE any Phase 15 analysis is run)

Added after 14a showed that cross-modal disagreement flags contradictory inputs (D cross_class AUROC 0.804 vs entropy 0.717)
although the model's predictions are still damaged. No new inference or training: the analysis reuses the per-lesion scores and
predictions already saved by Phase 14a (`phase14a_contradiction_scores_*.csv`). Every result is reported whatever it shows; no
further experiments are added without a new frozen decision. Statistical standard unchanged (lesion-clustered paired bootstrap,
B=3,000, 95% percentile CI, significant = CI excludes zero). Seeds 0-4, test split, Full stage, C+D,M.

## Phase 15 - Can disagreement-based rejection protect against contradiction?

**Question.** If the model rejects inputs whose risk score exceeds a threshold, does rejection based on disagreement remove the
damage caused by contradictory evidence better than rejection based on entropy?

**Design.** For each seed, a risk score is computed for every clean (unswapped) and swapped test input: entropy; disagreement;
combined (0.5 * entropy_norm + 0.5 * disagreement_norm), the components min-max normalised per seed using the CLEAN test inputs'
min and max only. The rejection threshold per seed and per score is the 80th percentile of that score over the clean test inputs
of the same seed (i.e. 80% of clean inputs are retained), a rule a deployer could fix without seeing contradictory data. The same
threshold is then applied to swapped inputs. Outcomes per swap condition (C/D/M x same_class/cross_class): (i) retention rate under
swap; (ii) macro F1 of the retained swapped inputs (pooled over seeds); (iii) macro F1 of the retained clean inputs; (iv) macro F1
of all clean inputs (reference, no rejection) and of all swapped inputs (no rejection).

**Pre-registered primary comparison:** D cross_class, outcome = macro F1 of retained swapped inputs, disagreement minus entropy
(paired, lesion-clustered); the same for combined minus entropy as a second test (2 tests, reported individually).
**Pre-registered interpretation:** CI excludes zero with disagreement better -> disagreement-based rejection protects against the
contradiction better than entropy-based rejection (the signal is usable at the decision layer); CI includes zero -> no detectable
advantage over entropy; CI excludes zero with disagreement worse -> entropy-based rejection is better. Secondary, descriptive:
retention rate under swap per score, retained-vs-clean macro-F1 gap, and all other swap conditions with CIs, no multiplicity-corrected
claims. Note (to be stated in the paper): retained-subset F1 is computed on different samples than clean full-coverage F1, so the
gap to the clean reference is descriptive, not a like-for-like recovery.
