"""
Phase 12 (ADDITIONAL_RESEARCH_PROTOCOL.md): risk-score mixing weight sweep.
risk(lambda) = lambda*entropy_norm + (1-lambda)*disagreement_norm  (lambda=1 entropy only, 0 disagreement only);
per-seed min-max normalisation as in evaluate.py. Grid {0.0,...,1.0}, 4 multimodal configs.
Curves: pooled AURC and error-detection AUROC vs lambda (+ mean over seeds). Single pre-registered test per config:
best-on-grid lambda* (lowest pooled AURC / highest pooled error-AUROC, excluding lambda=1) vs lambda=1, lesion-clustered
paired bootstrap (B=3000, 95% CI). Because lambda* is picked on the same data this is optimistic toward finding an
improvement (so a null is conservative); a Bonferroni-adjusted CI (10 grid values -> 99.5%) is also reported as a check.
Outputs: sweep_lambda_curves.csv, sweep_lambda_test.csv, sweep_lambda_summary.md, ../outputs/results/lambda_sweep.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bootstrap_ci_clustered import aurc_fast, err_auroc_fast, build_index

B = 3000
GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
R = Path(__file__).parent / "../outputs/results"
risk = pd.read_csv(R / "risk_scores_full_stage.csv")
curves, tests = [], []
fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharex=True)
for ci_, cfg in enumerate(["C,D", "C,M", "D,M", "C,D,M"]):
    s = risk[risk.modality_config == cfg].reset_index(drop=True)
    en, dn = np.empty(len(s)), np.empty(len(s))
    for sd in s.seed.unique():
        m = (s.seed == sd).values
        e, d = s.entropy.values[m], s.disagreement.values[m]
        en[m] = (e - e.min()) / max(e.max() - e.min(), 1e-8)
        dn[m] = (d - d.min()) / max(d.max() - d.min(), 1e-8)
    cor = s["correct"].values.astype(float)
    ra = {l: l * en + (1 - l) * dn for l in GRID}
    A = {l: aurc_fast(ra[l], cor) for l in GRID}
    U = {l: err_auroc_fast(ra[l], cor) for l in GRID}
    for l in GRID:
        curves.append(dict(modality_config=cfg, lam=l, aurc=A[l], error_auroc=U[l]))
    lam_a = min([l for l in GRID if l != 1.0], key=lambda l: A[l])
    lam_u = max([l for l in GRID if l != 1.0], key=lambda l: U[l])
    universe = sorted(set(s.lesion_id)); g, _ = build_index(s.lesion_id.values, s.lesion_id.values, universe)
    rng = np.random.RandomState(0); da, du = [], []
    for _ in range(B):
        draw = rng.randint(0, len(universe), size=len(universe))
        idx = np.concatenate([g[j] for j in draw]); c = cor[idx]
        da.append(aurc_fast(ra[lam_a][idx], c) - aurc_fast(ra[1.0][idx], c))
        du.append(err_auroc_fast(ra[lam_u][idx], c) - err_auroc_fast(ra[1.0][idx], c))
    da, du = np.array(da), np.array(du)
    q = lambda x, p: float(np.nanpercentile(x, p))
    la, ha, lu, hu = q(da, 2.5), q(da, 97.5), q(du, 2.5), q(du, 97.5)
    va = "SIGNIFICANT improvement" if ha < 0 else ("SIGNIFICANT worse" if la > 0 else "not significant")
    vu = "SIGNIFICANT improvement" if lu > 0 else ("SIGNIFICANT worse" if hu < 0 else "not significant")
    tests.append(dict(modality_config=cfg, lam_star_aurc=lam_a, delta_aurc=A[lam_a] - A[1.0], aurc_ci_lo=la, aurc_ci_hi=ha,
                      aurc_bonf_ci_lo=q(da, 0.25), aurc_bonf_ci_hi=q(da, 99.75), aurc_verdict=va,
                      lam_star_auroc=lam_u, delta_error_auroc=U[lam_u] - U[1.0], auroc_ci_lo=lu, auroc_ci_hi=hu,
                      auroc_bonf_ci_lo=q(du, 0.25), auroc_bonf_ci_hi=q(du, 99.75), auroc_verdict=vu))
    print(cfg, f"AURC lam*={lam_a} d={A[lam_a]-A[1.0]:+.4f} [{la:+.4f},{ha:+.4f}] {va} | errAUROC lam*={lam_u} d={U[lam_u]-U[1.0]:+.4f} [{lu:+.4f},{hu:+.4f}] {vu}", flush=True)
    axes[0, ci_].plot(GRID, [A[l] for l in GRID], marker="o", ms=3, color="#1f4e79")
    axes[0, ci_].axvline(0.5, color="gray", ls=":", lw=1)
    axes[0, ci_].set_title(f"C+D+M".replace("C+D+M", cfg.replace(",", "+")), fontsize=9)
    axes[1, ci_].plot(GRID, [U[l] for l in GRID], marker="o", ms=3, color="#b45f06")
    axes[1, ci_].axvline(0.5, color="gray", ls=":", lw=1)
    axes[1, ci_].set_xlabel(r"$\lambda$ (0 = disagreement, 1 = entropy)", fontsize=8)
axes[0, 0].set_ylabel("AURC (lower better)", fontsize=8); axes[1, 0].set_ylabel("Error-detection AUROC", fontsize=8)
for a in axes.ravel(): a.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(Path(__file__).parent / "../outputs/results/lambda_sweep.png", dpi=200)
pd.DataFrame(curves).to_csv(R / "sweep_lambda_curves.csv", index=False)
T = pd.DataFrame(tests); T.to_csv(R / "sweep_lambda_test.csv", index=False)
L = ["# Lambda Sweep (Phase 12)\n", "Grid 0.0-1.0 step 0.1; risk = lambda*entropy + (1-lambda)*disagreement. One test per config: best-on-grid lambda* vs lambda=1 (entropy alone), lesion-clustered paired bootstrap B=3000, 95% CI; Bonferroni (99.5%) CI also given. lambda* chosen on the same data (optimistic).\n",
     "| config | lam* (AURC) | dAURC | 95% CI | Bonf. CI | verdict | lam* (err-AUROC) | dAUROC | 95% CI | Bonf. CI | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    L.append(f"| {r.modality_config} | {r.lam_star_aurc} | {r.delta_aurc:+.4f} | [{r.aurc_ci_lo:+.4f}, {r.aurc_ci_hi:+.4f}] | [{r.aurc_bonf_ci_lo:+.4f}, {r.aurc_bonf_ci_hi:+.4f}] | {r.aurc_verdict} | {r.lam_star_auroc} | {r.delta_error_auroc:+.4f} | [{r.auroc_ci_lo:+.4f}, {r.auroc_ci_hi:+.4f}] | [{r.auroc_bonf_ci_lo:+.4f}, {r.auroc_bonf_ci_hi:+.4f}] | {r.auroc_verdict} |")
L.append("\n## Curves (pooled)\n")
C = pd.DataFrame(curves)
for cfg in ["C,D", "C,M", "D,M", "C,D,M"]:
    c = C[C.modality_config == cfg]
    L.append(f"**{cfg}** AURC: " + ", ".join(f"{r.lam:.1f}:{r.aurc:.4f}" for _, r in c.iterrows()))
    L.append(f"\n**{cfg}** err-AUROC: " + ", ".join(f"{r.lam:.1f}:{r.error_auroc:.4f}" for _, r in c.iterrows()) + "\n")
(R / "sweep_lambda_summary.md").write_text("\n".join(L))
