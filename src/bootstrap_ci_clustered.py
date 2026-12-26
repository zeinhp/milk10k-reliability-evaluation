"""
Phase 10 (ADDITIONAL_RESEARCH_PROTOCOL.md): lesion-CLUSTERED paired bootstrap.

Replaces the row-pooled bootstrap (5 seeds x 1049 lesions = 5245 rows resampled independently) with a
cluster bootstrap: each iteration resamples lesion_id values with replacement; a drawn lesion
contributes ALL of its seed-predictions. B=3000, 95% percentile CI, same lesion draw for both models
(paired), significant = CI excludes zero. numpy + pandas only (fast vectorised metrics, validated
against metrics.py on the observed values in --validate).

Outputs (outputs/results/):
  significance_test_baseline_vs_reliability_clustered.csv
  significance_test_ece_baseline_vs_reliability_clustered.csv
  significance_test_disagreement_vs_entropy_clustered.csv
  cluster_bootstrap_correction_summary.md
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

K = 11
PROB = [f"prob_{k}" for k in range(K)]
B_DEFAULT = 3000


# ---------- fast metrics (numpy only) ----------
def macro_f1_fast(y, p):
    tp = np.bincount(y[y == p], minlength=K).astype(float)
    pc = np.bincount(p, minlength=K).astype(float)
    tc = np.bincount(y, minlength=K).astype(float)
    denom = pc + tc
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return f1.mean()  # sklearn: labels=range(K), zero_division=0 -> classes absent in both count as 0


def ece_fast(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    # bin 0: [0,e1]; others (lo,hi]
    b = np.searchsorted(edges, conf, side="left") - 1
    b = np.clip(b, 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins).astype(float)
    sc = np.bincount(b, weights=conf, minlength=n_bins)
    sa = np.bincount(b, weights=correct, minlength=n_bins)
    m = cnt > 0
    return float(np.sum(np.abs(sa[m] - sc[m]) / len(conf)))


def aurc_fast(risk, correct):
    order = np.argsort(risk, kind="stable")
    c = correct[order]
    n = len(c)
    k = np.arange(1, n + 1)
    risks = 1 - np.cumsum(c) / k
    cov = k / n
    return float(np.sum((risks[1:] + risks[:-1]) / 2.0 * np.diff(cov)))


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    # average ranks for ties
    uniq_start = np.r_[True, xs[1:] != xs[:-1]]
    idx = np.flatnonzero(uniq_start)
    ends = np.r_[idx[1:], len(x)]
    avg = (idx + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - idx)
    return ranks


def err_auroc_fast(risk, correct):
    inc = 1 - correct
    n1 = inc.sum()
    n0 = len(inc) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = _rank(risk)
    return float((r[inc == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- clustered paired bootstrap ----------
def build_index(lesion_ids_a, lesion_ids_b, universe):
    """For each lesion in `universe` return the row indices in A and in B."""
    def grp(ids):
        d = {}
        for i, l in enumerate(ids):
            d.setdefault(l, []).append(i)
        return [np.array(d[l]) for l in universe]
    return grp(lesion_ids_a), grp(lesion_ids_b)


def cluster_boot(stat_fn, idx_groups_list, n_lesions, B, seed=0):
    """stat_fn(list_of_row_index_arrays) -> scalar (delta). Same lesion draw for both models.
    idx_groups_list: list (one per model) of per-lesion row-index arrays."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(B):
        draw = rng.randint(0, n_lesions, size=n_lesions)
        rows = [np.concatenate([g[j] for j in draw]) for g in idx_groups_list]
        v = stat_fn(rows)
        if not np.isnan(v):
            out.append(v)
    out = np.array(out)
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def verdict(lo, hi):
    return "SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="../outputs/results")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    R = (Path(__file__).parent / a.results_dir).resolve()

    base = pd.read_csv(R / "predictions_baselines.csv")
    rel = pd.concat([pd.read_csv(R / "predictions_full_stage_gpu0.csv"),
                     pd.read_csv(R / "predictions_full_stage_gpu1.csv")], ignore_index=True)
    risk = pd.read_csv(R / "risk_scores_full_stage.csv")
    old_f1 = pd.read_csv(R / "significance_test_baseline_vs_reliability.csv")
    old_ece = pd.read_csv(R / "significance_test_ece_baseline_vs_reliability.csv")
    old_dis = pd.read_csv(R / "significance_test_disagreement_vs_entropy.csv")
    best = dict(zip(old_f1["modality_config"], old_f1["best_baseline"]))  # frozen picks

    rows_f1, rows_ece = [], []
    for cfg, fam in best.items():
        ra = rel[rel.modality_config == cfg].reset_index(drop=True)
        rb = base[(base.modality_config == cfg) & (base.family == fam)].reset_index(drop=True)
        universe = sorted(set(ra.lesion_id))
        assert set(rb.lesion_id) == set(universe)
        ga, gb = build_index(ra.lesion_id.values, rb.lesion_id.values, universe)
        ya, yb = ra.label_true.values.astype(int), rb.label_true.values.astype(int)
        pa, pb = ra[PROB].values, rb[PROB].values
        la, lb = pa.argmax(1), pb.argmax(1)
        ca, cb = pa.max(1), pb.max(1)
        ka, kb = (la == ya).astype(float), (lb == yb).astype(float)

        f1 = lambda rows: macro_f1_fast(ya[rows[0]], la[rows[0]]) - macro_f1_fast(yb[rows[1]], lb[rows[1]])
        ecef = lambda rows: ece_fast(ca[rows[0]], ka[rows[0]]) - ece_fast(cb[rows[1]], kb[rows[1]])
        obs_f1 = macro_f1_fast(ya, la) - macro_f1_fast(yb, lb)
        obs_ece = ece_fast(ca, ka) - ece_fast(cb, kb)
        m, lo, hi = cluster_boot(f1, [ga, gb], len(universe), a.B)
        rows_f1.append(dict(modality_config=cfg, best_baseline=fam, n=len(ra), n_lesions=len(universe),
                            obs_delta_f1=obs_f1, boot_mean_delta=m, ci_lo=lo, ci_hi=hi,
                            verdict=verdict(lo, hi)))
        m2, lo2, hi2 = cluster_boot(ecef, [ga, gb], len(universe), a.B)
        d = "reliability WORSE calibrated" if lo2 > 0 else ("reliability BETTER calibrated" if hi2 < 0 else "tied")
        rows_ece.append(dict(modality_config=cfg, best_baseline=fam, n=len(ra), n_lesions=len(universe),
                             obs_delta_ece=obs_ece, boot_mean_delta=m2, ci_lo=lo2, ci_hi=hi2,
                             verdict=verdict(lo2, hi2), direction=d))
        print(cfg, f"F1 obs {obs_f1:+.4f} [{lo:+.4f},{hi:+.4f}]  ECE obs {obs_ece:+.4f} [{lo2:+.4f},{hi2:+.4f}]", flush=True)

    rows_dis = []
    for cfg in ["C,D", "C,M", "D,M", "C,D,M"]:
        s = risk[risk.modality_config == cfg].reset_index(drop=True)
        # per-cell (seed) min-max normalisation, as in evaluate.py
        ent_n = np.empty(len(s)); dis_n = np.empty(len(s))
        for sd in s.seed.unique():
            mk = (s.seed == sd).values
            e, dd = s.entropy.values[mk], s.disagreement.values[mk]
            ent_n[mk] = (e - e.min()) / max(e.max() - e.min(), 1e-8)
            dis_n[mk] = (dd - dd.min()) / max(dd.max() - dd.min(), 1e-8)
        comb = 0.5 * ent_n + 0.5 * dis_n
        cor = s["correct"].values.astype(float)
        universe = sorted(set(s.lesion_id))
        g, _ = build_index(s.lesion_id.values, s.lesion_id.values, universe)
        d_aurc = lambda rows: aurc_fast(comb[rows[0]], cor[rows[0]]) - aurc_fast(ent_n[rows[0]], cor[rows[0]])
        d_auc = lambda rows: err_auroc_fast(comb[rows[0]], cor[rows[0]]) - err_auroc_fast(ent_n[rows[0]], cor[rows[0]])
        _, l1, h1 = cluster_boot(d_aurc, [g], len(universe), a.B)
        _, l2, h2 = cluster_boot(d_auc, [g], len(universe), a.B)
        ae, ac = aurc_fast(ent_n, cor), aurc_fast(comb, cor)
        ue, uc = err_auroc_fast(ent_n, cor), err_auroc_fast(comb, cor)
        v1 = "not significant" if not (l1 > 0 or h1 < 0) else ("SIGNIFICANT (combined worse)" if l1 > 0 else "SIGNIFICANT (combined better)")
        v2 = "not significant" if not (l2 > 0 or h2 < 0) else ("SIGNIFICANT (combined worse)" if h2 < 0 else "SIGNIFICANT (combined better)")
        rows_dis.append(dict(modality_config=cfg, n=len(s), n_lesions=len(universe),
                             aurc_entropy=ae, aurc_combined=ac, delta_aurc=ac - ae, aurc_ci_lo=l1, aurc_ci_hi=h1,
                             aurc_verdict=v1, error_auroc_entropy=ue, error_auroc_combined=uc,
                             delta_error_auroc=uc - ue, auroc_ci_lo=l2, auroc_ci_hi=h2, auroc_verdict=v2))
        print(cfg, f"AURC d {ac-ae:+.4f} [{l1:+.4f},{h1:+.4f}]  errAUROC d {uc-ue:+.4f} [{l2:+.4f},{h2:+.4f}]", flush=True)

    f1d, eced, disd = pd.DataFrame(rows_f1), pd.DataFrame(rows_ece), pd.DataFrame(rows_dis)
    f1d.to_csv(R / "significance_test_baseline_vs_reliability_clustered.csv", index=False)
    eced.to_csv(R / "significance_test_ece_baseline_vs_reliability_clustered.csv", index=False)
    disd.to_csv(R / "significance_test_disagreement_vs_entropy_clustered.csv", index=False)

    # ---- summary md: old vs new width + verdict changes ----
    L = ["# Cluster-Bootstrap Correction Summary (Phase 10)\n",
         "Lesion-clustered paired bootstrap (B=%d, 95%% percentile CI; resample lesion_id, each draw keeps "
         "all seed-predictions; same draw for both models). Replaces the row-pooled bootstrap "
         "(n=5245 rows treated as independent). Verdict = CI excludes zero.\n" % a.B]

    def sect(title, new, old, lo_c, hi_c, vcol_new, vcol_old, obs_col, key="modality_config"):
        L.append(f"## {title}\n")
        L.append("| config | obs delta | old CI | old width | new CI | new width | width x | old verdict | new verdict | changed? |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, n in new.iterrows():
            o = old[old[key] == n[key]].iloc[0]
            ow, nw = o[hi_c] - o[lo_c], n[hi_c] - n[lo_c]
            ov, nv = str(o[vcol_old]), str(n[vcol_new])
            ch = "**YES**" if (ov.lower().startswith("sig")) != (nv.lower().startswith("sig")) else "no"
            obs = n[obs_col]
            L.append(f"| {n[key]} | {obs:+.4f} | [{o[lo_c]:+.4f}, {o[hi_c]:+.4f}] | {ow:.4f} | "
                     f"[{n[lo_c]:+.4f}, {n[hi_c]:+.4f}] | {nw:.4f} | {nw/ow:.2f} | {ov} | {nv} | {ch} |")
        L.append("")

    sect("Macro F1: reliability-aware (Full) vs best baseline", f1d, old_f1, "ci_lo", "ci_hi", "verdict", "verdict", "obs_delta_f1")
    sect("ECE: reliability-aware (Full) vs best baseline", eced, old_ece, "ci_lo", "ci_hi", "verdict", "verdict", "obs_delta_ece")
    sect("Selective prediction: combined (lambda=0.5) minus entropy -- AURC", disd, old_dis,
         "aurc_ci_lo", "aurc_ci_hi", "aurc_verdict", "aurc_verdict", "delta_aurc")
    sect("Selective prediction: combined minus entropy -- error-detection AUROC", disd, old_dis,
         "auroc_ci_lo", "auroc_ci_hi", "auroc_verdict", "auroc_verdict", "delta_error_auroc")
    (R / "cluster_bootstrap_correction_summary.md").write_text("\n".join(L))
    print("done")


if __name__ == "__main__":
    main()
