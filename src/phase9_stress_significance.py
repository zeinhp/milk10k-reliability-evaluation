"""
Phase 9: lesion-clustered paired bootstrap on the contradictory-evidence stress test.
For each swap_modality x swap_type: damage_stage = macroF1(swap) - macroF1(no swap) at that stage (pooled over
5 seeds); delta = damage_Full - damage_A1. Each resample draws lesion_ids with replacement (all seeds' rows of a
drawn lesion included), same draw for A1/Full/swap/no-swap. B=3000, 95% percentile CI.
Pre-registered reading: CI excludes 0 -> reliability mechanism changes vulnerability (sign gives direction);
CI includes 0 -> no significant protection.
Input : outputs/results/stress_test_perlesion*.csv   Output: significance_test_stress_contradiction.csv
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from bootstrap_ci_clustered import macro_f1_fast

B = 3000
R = Path(__file__).parent / "../outputs/results"
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "stress_test_perlesion*.csv")))], ignore_index=True)
lesions = sorted(df.lesion_id.unique()); L = len(lesions); lid = {l: i for i, l in enumerate(lesions)}
df["li"] = df.lesion_id.map(lid)

def cell(stage, sm, st):
    s = df[(df.ablation_stage == stage) & (df.swap_modality == sm) & (df.swap_type == st)].reset_index(drop=True)
    g = [np.flatnonzero(s.li.values == i) for i in range(L)]
    return s.label_true.values.astype(int), s.label_pred.values.astype(int), g

def f1_at(c, draw):
    y, p, g = c
    idx = np.concatenate([g[j] for j in draw])
    return macro_f1_fast(y[idx], p[idx])

rows = []
for sm in ["C", "D", "M"]:
    for st in ["same_class", "cross_class"]:
        cs = {k: cell(k[0], k[1], k[2]) for k in [("A1", sm, st), ("Full", sm, st), ("A1", "N", "none"), ("Full", "N", "none")]}
        rng = np.random.RandomState(0); vals = []
        for _ in range(B):
            d = rng.randint(0, L, size=L)
            dm_a1 = f1_at(cs[("A1", sm, st)], d) - f1_at(cs[("A1", "N", "none")], d)
            dm_fu = f1_at(cs[("Full", sm, st)], d) - f1_at(cs[("Full", "N", "none")], d)
            vals.append((dm_fu - dm_a1, dm_a1, dm_fu))
        v = np.array(vals); full = np.arange(L)
        o_a1 = f1_at(cs[("A1", sm, st)], full) - f1_at(cs[("A1", "N", "none")], full)
        o_fu = f1_at(cs[("Full", sm, st)], full) - f1_at(cs[("Full", "N", "none")], full)
        lo, hi = np.percentile(v[:, 0], [2.5, 97.5])
        verdict = ("SIGNIFICANT (Full more robust)" if lo > 0 else "SIGNIFICANT (Full more vulnerable)") if (lo > 0 or hi < 0) else "not significant"
        rows.append(dict(swap_modality=sm, swap_type=st, a1_damage=o_a1, full_damage=o_fu, delta_full_minus_a1=o_fu - o_a1,
                         ci_lo=lo, ci_hi=hi, a1_damage_ci_lo=np.percentile(v[:, 1], 2.5), a1_damage_ci_hi=np.percentile(v[:, 1], 97.5),
                         full_damage_ci_lo=np.percentile(v[:, 2], 2.5), full_damage_ci_hi=np.percentile(v[:, 2], 97.5), verdict=verdict))
        print(sm, st, f"A1 {o_a1:+.3f} Full {o_fu:+.3f} delta {o_fu-o_a1:+.3f} [{lo:+.3f},{hi:+.3f}] {verdict}", flush=True)
pd.DataFrame(rows).to_csv(R / "significance_test_stress_contradiction.csv", index=False)
