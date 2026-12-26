"""
Phase 15 (frozen protocol, ADDITIONAL_RESEARCH_PROTOCOL.md 'Phase 15 Addendum'): can disagreement-based rejection protect against
contradictory evidence? Threshold per seed/score = 80th percentile of the score over the clean test inputs of that seed (retain <=thr),
applied to swapped inputs. Outcome: macro F1 of retained swapped inputs; primary D cross_class, disagreement - entropy and
combined - entropy (paired, lesion-clustered, B=3000, 95% CI). Thresholds are recomputed inside every bootstrap resample.
Outputs: phase15_rejection.csv, phase15_summary.md
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from bootstrap_ci_clustered import macro_f1_fast

B = 3000; Q = 80
R = Path(__file__).parent / "../outputs/results"
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase14a_contradiction_scores_*.csv")))], ignore_index=True)
a = a.drop_duplicates(["seed", "swap_modality", "swap_type", "lesion_id"])
lesions = sorted(a.lesion_id.unique()); L = len(lesions); lid = {l: i for i, l in enumerate(lesions)}
SC = ["entropy", "disagreement", "combined"]
clean = a[a.swap_modality == "N"].reset_index(drop=True)
mins = {sd: (clean[clean.seed == sd].entropy.min(), clean[clean.seed == sd].entropy.max(),
             clean[clean.seed == sd].disagreement.min(), clean[clean.seed == sd].disagreement.max()) for sd in range(5)}
def scores(df):
    e = np.empty(len(df)); d = np.empty(len(df))
    for sd in range(5):
        m = (df.seed == sd).values; e0, e1, d0, d1 = mins[sd]
        e[m] = (df.entropy.values[m] - e0) / max(e1 - e0, 1e-8); d[m] = (df.disagreement.values[m] - d0) / max(d1 - d0, 1e-8)
    return {"entropy": e, "disagreement": d, "combined": 0.5 * e + 0.5 * d}
def groups(li):
    order = np.argsort(li, kind="stable"); st = np.searchsorted(li[order], np.arange(L)); en = np.searchsorted(li[order], np.arange(L), side="right")
    return [order[st[i]:en[i]] for i in range(L)]
cs = scores(clean); cy = clean.label_true.values.astype(int); cp = clean.label_pred.values.astype(int); cseed = clean.seed.values
cg = groups(clean.lesion_id.map(lid).values)

def stats(idx_c, idx_s, S, sy, sp, sseed, SS):
    """returns dict score -> (retention_swapped, f1_ret_swapped, f1_ret_clean)"""
    out = {}
    for k in SC:
        keep_s, keep_c = [], []
        for sd in range(5):
            mc = idx_c[cseed[idx_c] == sd]; ms = idx_s[sseed[idx_s] == sd]
            if len(mc) == 0: continue
            thr = np.percentile(cs[k][mc], Q)
            keep_c.append(mc[cs[k][mc] <= thr]); keep_s.append(ms[SS[k][ms] <= thr])
        kc = np.concatenate(keep_c); ks = np.concatenate(keep_s)
        out[k] = (len(ks) / max(len(idx_s), 1), macro_f1_fast(sy[ks], sp[ks]), macro_f1_fast(cy[kc], cp[kc]))
    return out

rows = []; md = ["# Phase 15 - disagreement-based rejection under contradiction (frozen protocol)\n",
                 f"Threshold: {Q}th percentile of the score on clean inputs of the same seed (80% of clean retained); outcome: macro F1 of retained swapped inputs, Full stage, C+D,M, pooled over 5 seeds; lesion-clustered paired bootstrap (B={B}), thresholds recomputed per resample.\n"]
for sm in ["C", "D", "M"]:
    for st in ["same_class", "cross_class"]:
        sw = a[(a.swap_modality == sm) & (a.swap_type == st)].reset_index(drop=True)
        SS = scores(sw); sy = sw.label_true.values.astype(int); sp = sw.label_pred.values.astype(int); sseed = sw.seed.values
        sg = groups(sw.lesion_id.map(lid).values)
        allc = np.arange(len(clean)); alls = np.arange(len(sw))
        f1_clean_all = macro_f1_fast(cy, cp); f1_swap_all = macro_f1_fast(sy, sp)
        obs = stats(allc, alls, cs, sy, sp, sseed, SS)
        rng = np.random.RandomState(0); bs = {k: [] for k in SC}
        for _ in range(B):
            d = rng.randint(0, L, size=L)
            ic = np.concatenate([cg[j] for j in d]); isw = np.concatenate([sg[j] for j in d])
            r = stats(ic, isw, cs, sy, sp, sseed, SS)
            for k in SC: bs[k].append(r[k])
        bs = {k: np.array(v) for k, v in bs.items()}   # columns: retention, f1_ret_swap, f1_ret_clean
        pct = lambda x, p: float(np.nanpercentile(x, p))
        row = dict(swap_modality=sm, swap_type=st, f1_clean_all=f1_clean_all, f1_swapped_all=f1_swap_all)
        for k in SC:
            row.update({f"{k}_retention": obs[k][0], f"{k}_f1_ret_swapped": obs[k][1], f"{k}_f1_ret_swapped_lo": pct(bs[k][:, 1], 2.5), f"{k}_f1_ret_swapped_hi": pct(bs[k][:, 1], 97.5), f"{k}_f1_ret_clean": obs[k][2]})
        for k in ["disagreement", "combined"]:
            dd = bs[k][:, 1] - bs["entropy"][:, 1]
            row.update({f"{k}_minus_entropy_f1ret": obs[k][1] - obs["entropy"][1], f"{k}_minus_entropy_lo": pct(dd, 2.5), f"{k}_minus_entropy_hi": pct(dd, 97.5)})
        rows.append(row)
        print("15", sm, st, f"clean {f1_clean_all:.3f} swapped {f1_swap_all:.3f} | retained-swapped F1 ent {obs['entropy'][1]:.3f} dis {obs['disagreement'][1]:.3f} comb {obs['combined'][1]:.3f} | "
              f"dis-ent {row['disagreement_minus_entropy_f1ret']:+.3f} [{row['disagreement_minus_entropy_lo']:+.3f},{row['disagreement_minus_entropy_hi']:+.3f}] comb-ent {row['combined_minus_entropy_f1ret']:+.3f} [{row['combined_minus_entropy_lo']:+.3f},{row['combined_minus_entropy_hi']:+.3f}] | retention ent {obs['entropy'][0]:.2f} dis {obs['disagreement'][0]:.2f} comb {obs['combined'][0]:.2f}", flush=True)
P = pd.DataFrame(rows); P.to_csv(R / "phase15_rejection.csv", index=False)
md += ["| swap | type | F1 clean (all) | F1 swapped (all) | retention swapped (ent / dis / comb) | F1 retained swapped (ent / dis / comb) | dis - ent [95% CI] | comb - ent [95% CI] |", "|---|---|---|---|---|---|---|---|"]
for _, r in P.iterrows():
    md.append(f"| {r.swap_modality} | {r.swap_type} | {r.f1_clean_all:.3f} | {r.f1_swapped_all:.3f} | {r.entropy_retention:.2f} / {r.disagreement_retention:.2f} / {r.combined_retention:.2f} | {r.entropy_f1_ret_swapped:.3f} / {r.disagreement_f1_ret_swapped:.3f} / {r.combined_f1_ret_swapped:.3f} | {r.disagreement_minus_entropy_f1ret:+.3f} [{r.disagreement_minus_entropy_lo:+.3f}, {r.disagreement_minus_entropy_hi:+.3f}] | {r.combined_minus_entropy_f1ret:+.3f} [{r.combined_minus_entropy_lo:+.3f}, {r.combined_minus_entropy_hi:+.3f}] |")
(R / "phase15_summary.md").write_text("\n".join(md)); print("done")
