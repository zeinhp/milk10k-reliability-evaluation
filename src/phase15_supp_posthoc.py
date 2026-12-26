# POST HOC supplementary (not frozen): error-detection within swapped inputs at the frozen clean-80% thresholds
import runpy, numpy as np, pandas as pd
from bootstrap_ci_clustered import err_auroc_fast
import glob
from pathlib import Path
R = Path("../outputs/results")
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase14a_contradiction_scores_*.csv")))]).drop_duplicates(["seed","swap_modality","swap_type","lesion_id"])
clean = a[a.swap_modality=="N"]
mm = {sd:(clean[clean.seed==sd].entropy.min(),clean[clean.seed==sd].entropy.max(),clean[clean.seed==sd].disagreement.min(),clean[clean.seed==sd].disagreement.max()) for sd in range(5)}
def sc(df):
    e=np.empty(len(df)); d=np.empty(len(df))
    for sd in range(5):
        m=(df.seed==sd).values; e0,e1,d0,d1=mm[sd]
        e[m]=(df.entropy.values[m]-e0)/(e1-e0); d[m]=(df.disagreement.values[m]-d0)/(d1-d0)
    return {"entropy":e,"disagreement":d,"combined":0.5*e+0.5*d}
cs=sc(clean.reset_index(drop=True)); cseed=clean.seed.values
for sm,st in [("D","cross_class"),("D","same_class"),("C","cross_class")]:
    sw=a[(a.swap_modality==sm)&(a.swap_type==st)].reset_index(drop=True); S=sc(sw); ok=(sw.label_true==sw.label_pred).values
    print(sm,st,"swapped accuracy",round(ok.mean(),3))
    for k in S:
        rej=np.zeros(len(sw),bool)
        for sd in range(5):
            thr=np.percentile(cs[k][cseed==sd],80); m=(sw.seed==sd).values; rej[m]=S[k][m]>thr
        print(f"  {k:12s} errAUROC(swapped) {err_auroc_fast(S[k],ok.astype(float)):.3f} | rejected: wrong {rej[~ok].mean():.2f} correct {rej[ok].mean():.2f} | retained accuracy {ok[~rej].mean():.3f}")
