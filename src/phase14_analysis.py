"""
Phase 14 analysis (frozen protocol, ADDITIONAL_RESEARCH_PROTOCOL.md "Phase 14 Addendum").
14a: swapped-vs-unswapped detection AUROC (entropy, disagreement, combined lambda=0.5), D cross_class primary.
14b: damage(Full) - damage(baseline), clustered paired bootstrap, D cross_class primary.
14c: lambda chosen on validation (argmin AURC / argmax err-AUROC), applied once on test.
Lesion-clustered bootstrap, B=3000, 95% percentile CI.
Outputs: phase14a_detection.csv, phase14b_baseline_damage.csv, phase14c_lambda_val.csv, phase14_summary.md
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from bootstrap_ci_clustered import macro_f1_fast, aurc_fast, err_auroc_fast

B = 3000
R = Path(__file__).parent / "../outputs/results"
pct = lambda x, p: float(np.nanpercentile(x, p))
mm = lambda v: (v - v.min()) / max(v.max() - v.min(), 1e-8)
md = ["# Phase 14 follow-up analyses (frozen protocol)\n"]

# ---------------- 14a ----------------
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase14a_contradiction_scores_*.csv")))], ignore_index=True)
a = a.drop_duplicates(["seed", "swap_modality", "swap_type", "lesion_id"])
lesions = sorted(a.lesion_id.unique()); L = len(lesions); lid = {l: i for i, l in enumerate(lesions)}
base = a[a.swap_modality == "N"]
rows = []
for sm in ["C", "D", "M"]:
    for st in ["same_class", "cross_class"]:
        sw = a[(a.swap_modality == sm) & (a.swap_type == st)]
        u = pd.concat([sw.assign(swapped=1), base.assign(swapped=0)], ignore_index=True)
        en, dn = np.empty(len(u)), np.empty(len(u))
        for sd in u.seed.unique():
            m = (u.seed == sd).values
            en[m] = mm(u.entropy.values[m]); dn[m] = mm(u.disagreement.values[m])
        sc = {"entropy": en, "disagreement": dn, "combined": 0.5 * en + 0.5 * dn}
        corr = (1 - u.swapped.values).astype(float)  # swapped = "positive" (incorrect-equivalent)
        li = u.lesion_id.map(lid).values
        order = np.argsort(li, kind="stable"); starts = np.searchsorted(li[order], np.arange(L)); ends = np.searchsorted(li[order], np.arange(L), side="right")
        g = [order[starts[i]:ends[i]] for i in range(L)]
        obs = {k: err_auroc_fast(v, corr) for k, v in sc.items()}
        rng = np.random.RandomState(0); bs = {k: [] for k in sc}
        for _ in range(B):
            d = rng.randint(0, L, size=L); idx = np.concatenate([g[j] for j in d]); c = corr[idx]
            for k, v in sc.items(): bs[k].append(err_auroc_fast(v[idx], c))
        bs = {k: np.array(v) for k, v in bs.items()}
        dd = bs["disagreement"] - bs["entropy"]; dc = bs["combined"] - bs["entropy"]
        r = dict(swap_modality=sm, swap_type=st)
        for k in sc: r.update({f"auroc_{k}": obs[k], f"auroc_{k}_lo": pct(bs[k], 2.5), f"auroc_{k}_hi": pct(bs[k], 97.5)})
        r.update(dis_minus_ent=obs["disagreement"] - obs["entropy"], dis_minus_ent_lo=pct(dd, 2.5), dis_minus_ent_hi=pct(dd, 97.5),
                 comb_minus_ent=obs["combined"] - obs["entropy"], comb_minus_ent_lo=pct(dc, 2.5), comb_minus_ent_hi=pct(dc, 97.5))
        rows.append(r)
        print("14a", sm, st, {k: round(obs[k], 3) for k in obs}, f"dis-ent {r['dis_minus_ent']:+.3f} [{r['dis_minus_ent_lo']:+.3f},{r['dis_minus_ent_hi']:+.3f}]", flush=True)
A = pd.DataFrame(rows); A.to_csv(R / "phase14a_detection.csv", index=False)
md += ["## 14a - detection of contradictory evidence (swapped vs unswapped, AUROC, Full stage, C+D,M)\n",
       "| swap | type | AUROC entropy [95% CI] | AUROC disagreement [95% CI] | AUROC combined | dis-ent [95% CI] |", "|---|---|---|---|---|---|"]
for _, r in A.iterrows():
    md.append(f"| {r.swap_modality} | {r.swap_type} | {r.auroc_entropy:.3f} [{r.auroc_entropy_lo:.3f}, {r.auroc_entropy_hi:.3f}] | {r.auroc_disagreement:.3f} [{r.auroc_disagreement_lo:.3f}, {r.auroc_disagreement_hi:.3f}] | {r.auroc_combined:.3f} | {r.dis_minus_ent:+.3f} [{r.dis_minus_ent_lo:+.3f}, {r.dis_minus_ent_hi:+.3f}] |")
p = A[(A.swap_modality == "D") & (A.swap_type == "cross_class")].iloc[0]
ca = p.auroc_disagreement_lo > 0.5; cb = p.dis_minus_ent_lo > 0
md.append(f"\nPrimary (D cross_class): (a) disagreement AUROC CI lower bound > 0.5: **{ca}** (lower={p.auroc_disagreement_lo:.3f}); (b) dis-ent > 0: **{cb}** (lower={p.dis_minus_ent_lo:+.3f}). "
          + ("=> signal present, not exploited." if ca and cb else "=> detects contradiction no better than entropy." if ca else "=> mechanism does not detect contradiction."))

# ---------------- 14b ----------------
fu = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "stress_test_perlesion*.csv")))], ignore_index=True)
fu = fu[fu.ablation_stage == "Full"].rename(columns={})
bl = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase14b_baseline_stress_*.csv")))], ignore_index=True)
bl = bl.drop_duplicates(["seed", "model", "swap_modality", "swap_type", "lesion_id"])
def cell(df, sm, st):
    s = df[(df.swap_modality == sm) & (df.swap_type == st)]
    li = s.lesion_id.map(lid).values
    order = np.argsort(li, kind="stable"); starts = np.searchsorted(li[order], np.arange(L)); ends = np.searchsorted(li[order], np.arange(L), side="right")
    return s.label_true.values.astype(int), s.label_pred.values.astype(int), [order[starts[i]:ends[i]] for i in range(L)]
def f1_at(c, d):
    y, p_, g = c; idx = np.concatenate([g[j] for j in d]); return macro_f1_fast(y[idx], p_[idx])
rows = []
for sm in ["C", "D", "M"]:
    for st in ["same_class", "cross_class"]:
        fc = (cell(fu, sm, st), cell(fu, "N", "none"))
        for fam in ["naive_concat", "late_fusion", "gated_fusion"]:
            b = bl[bl.model == fam]; bc = (cell(b, sm, st), cell(b, "N", "none"))
            rng = np.random.RandomState(0); v = []
            for _ in range(B):
                d = rng.randint(0, L, size=L)
                dfull = f1_at(fc[0], d) - f1_at(fc[1], d); dbase = f1_at(bc[0], d) - f1_at(bc[1], d)
                v.append((dfull - dbase, dbase, dfull))
            v = np.array(v); full = np.arange(L)
            of = f1_at(fc[0], full) - f1_at(fc[1], full); ob = f1_at(bc[0], full) - f1_at(bc[1], full)
            lo, hi = np.percentile(v[:, 0], [2.5, 97.5])
            ver = ("SIGNIFICANT (Full more robust)" if lo > 0 else "SIGNIFICANT (Full more vulnerable)") if (lo > 0 or hi < 0) else "not significant"
            rows.append(dict(swap_modality=sm, swap_type=st, baseline=fam, full_damage=of, baseline_damage=ob, delta_full_minus_baseline=of - ob,
                             ci_lo=lo, ci_hi=hi, baseline_damage_ci_lo=np.percentile(v[:, 1], 2.5), baseline_damage_ci_hi=np.percentile(v[:, 1], 97.5), verdict=ver))
            print("14b", sm, st, fam, f"Full {of:+.3f} base {ob:+.3f} d {of-ob:+.3f} [{lo:+.3f},{hi:+.3f}] {ver}", flush=True)
Bd = pd.DataFrame(rows); Bd.to_csv(R / "phase14b_baseline_damage.csv", index=False)
md += ["\n## 14b - macro-F1 damage under contradiction, Full vs baselines (C+D,M)\n",
       "| swap | type | baseline | damage Full | damage baseline | Full - baseline [95% CI] | verdict |", "|---|---|---|---|---|---|---|"]
for _, r in Bd.iterrows():
    md.append(f"| {r.swap_modality} | {r.swap_type} | {r.baseline} | {r.full_damage:+.3f} | {r.baseline_damage:+.3f} | {r.delta_full_minus_baseline:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.verdict} |")

# ---------------- 14c ----------------
GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
val = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "risk_scores_full_stage_val_*.csv")))], ignore_index=True).drop_duplicates(["seed", "modality_config", "lesion_id"])
test = pd.read_csv(R / "risk_scores_full_stage.csv")
def prep(df):
    en, dn = np.empty(len(df)), np.empty(len(df))
    for sd in df.seed.unique():
        m = (df.seed == sd).values
        en[m] = mm(df.entropy.values[m]); dn[m] = mm(df.disagreement.values[m])
    return en, dn, df["correct"].values.astype(float)
rows = []
for cfg in ["C,D", "C,M", "D,M", "C,D,M"]:
    v = val[val.modality_config == cfg].reset_index(drop=True); t = test[test.modality_config == cfg].reset_index(drop=True)
    ve, vd, vc = prep(v); te, td, tc = prep(t)
    VA = {l: aurc_fast(l * ve + (1 - l) * vd, vc) for l in GRID}; VU = {l: err_auroc_fast(l * ve + (1 - l) * vd, vc) for l in GRID}
    lv = min(GRID, key=lambda l: VA[l]); lu = max(GRID, key=lambda l: VU[l])
    ra = lambda l: l * te + (1 - l) * td
    universe = sorted(set(t.lesion_id)); Lt = len(universe); tid = {l: i for i, l in enumerate(universe)}
    li = t.lesion_id.map(tid).values
    order = np.argsort(li, kind="stable"); st_ = np.searchsorted(li[order], np.arange(Lt)); en_ = np.searchsorted(li[order], np.arange(Lt), side="right")
    g = [order[st_[i]:en_[i]] for i in range(Lt)]
    comps = {"aurc_vs_1": (lambda idx: aurc_fast(ra(lv)[idx], tc[idx]) - aurc_fast(ra(1.0)[idx], tc[idx])),
             "aurc_vs_05": (lambda idx: aurc_fast(ra(lv)[idx], tc[idx]) - aurc_fast(ra(0.5)[idx], tc[idx])),
             "auroc_vs_1": (lambda idx: err_auroc_fast(ra(lu)[idx], tc[idx]) - err_auroc_fast(ra(1.0)[idx], tc[idx])),
             "auroc_vs_05": (lambda idx: err_auroc_fast(ra(lu)[idx], tc[idx]) - err_auroc_fast(ra(0.5)[idx], tc[idx]))}
    obs = {k: f(np.arange(len(tc))) for k, f in comps.items()}
    rng = np.random.RandomState(0); bs = {k: [] for k in comps}
    for _ in range(B):
        d = rng.randint(0, Lt, size=Lt); idx = np.concatenate([g[j] for j in d])
        for k, f in comps.items(): bs[k].append(f(idx))
    r = dict(modality_config=cfg, lambda_val_aurc=lv, lambda_val_auroc=lu)
    for k in comps:
        lo, hi = pct(bs[k], 2.5), pct(bs[k], 97.5); r.update({k: obs[k], k + "_lo": lo, k + "_hi": hi})
    r["aurc_vs_1_verdict"] = "CONFIRMED" if r["aurc_vs_1_hi"] < 0 else "not confirmed"
    r["auroc_vs_1_verdict"] = "CONFIRMED" if r["auroc_vs_1_lo"] > 0 else "not confirmed"
    rows.append(r)
    print("14c", cfg, f"lam_val(AURC)={lv} d={obs['aurc_vs_1']:+.4f} [{r['aurc_vs_1_lo']:+.4f},{r['aurc_vs_1_hi']:+.4f}] {r['aurc_vs_1_verdict']} | lam_val(AUROC)={lu} d={obs['auroc_vs_1']:+.4f} [{r['auroc_vs_1_lo']:+.4f},{r['auroc_vs_1_hi']:+.4f}] {r['auroc_vs_1_verdict']}", flush=True)
C = pd.DataFrame(rows); C.to_csv(R / "phase14c_lambda_val.csv", index=False)
md += ["\n## 14c - lambda selected on validation, applied once to test\n",
       "| config | lam_val (AURC) | dAURC vs lam=1 [95% CI] | verdict | dAURC vs 0.5 [95% CI] | lam_val (AUROC) | dAUROC vs 1 [95% CI] | verdict | dAUROC vs 0.5 [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
for _, r in C.iterrows():
    md.append(f"| {r.modality_config} | {r.lambda_val_aurc} | {r.aurc_vs_1:+.4f} [{r.aurc_vs_1_lo:+.4f}, {r.aurc_vs_1_hi:+.4f}] | {r.aurc_vs_1_verdict} | {r.aurc_vs_05:+.4f} [{r.aurc_vs_05_lo:+.4f}, {r.aurc_vs_05_hi:+.4f}] | {r.lambda_val_auroc} | {r.auroc_vs_1:+.4f} [{r.auroc_vs_1_lo:+.4f}, {r.auroc_vs_1_hi:+.4f}] | {r.auroc_vs_1_verdict} | {r.auroc_vs_05:+.4f} [{r.auroc_vs_05_lo:+.4f}, {r.auroc_vs_05_hi:+.4f}] |")
(R / "phase14_summary.md").write_text("\n".join(md))
print("done")
