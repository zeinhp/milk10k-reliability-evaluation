#!/usr/bin/env python3
"""Exploratory paired lesion-cluster bootstrap from archived predictions; no inference.
ECE uses 15 equal-width top-confidence bins, pooling seed predictions. The same
lesion draw is shared by each comparison. Baselines were examined on test data;
intervals are conditional, unadjusted for selection or multiplicity.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/results'
OUT = DATA / 'exploratory_ece_lesion_bootstrap'
OUT.mkdir(exist_ok=True)
files = [DATA / 'predictions_baselines.csv', DATA / 'predictions_full_stage_gpu0.csv', DATA / 'predictions_full_stage_gpu1.csv']
base = pd.read_csv(files[0]); full = pd.concat([pd.read_csv(p) for p in files[1:]], ignore_index=True)
full['family'] = 'reliability_aware'
df = pd.concat([base, full], ignore_index=True)
keys = ['modality_config','seed','lesion_id']
assert not df.duplicated(['family'] + keys).any()
probs = df[[f'prob_{i}' for i in range(11)]].to_numpy()
assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-5)
df['confidence'] = probs.max(axis=1)
df['correct'] = (df.label_true == df.label_pred).astype(int)
assert np.array_equal(probs.argmax(axis=1),df.label_pred.to_numpy())
df['bin'] = np.minimum((df.confidence * 15).astype(int),14)
rng = np.random.default_rng(20261115)
rows = []
def ece(a):
    count, conf, cor = np.split(a,3,axis=-1)
    return np.abs(cor-conf).sum(axis=-1)/count.sum(axis=-1)
def stats(frame, ids):
    ix = pd.Index(ids).get_indexer(frame.lesion_id)
    assert (ix>=0).all()
    bins = frame['bin'].to_numpy(); n=len(ids)
    result=np.zeros((n,45))
    for offset, values in [(0,np.ones(len(frame))),(15,frame.confidence.to_numpy()),(30,frame.correct.to_numpy())]:
        np.add.at(result,(ix,offset+bins),values)
    return result
for config, group in df.groupby('modality_config',sort=True):
    rel=group[group.family=='reliability_aware'].sort_values(['seed','lesion_id'])
    ids=np.sort(rel.lesion_id.unique()); n=len(ids)
    weights=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(3000)]).astype(float)
    rs=stats(rel,ids); rpoint=float(ece(rs.sum(axis=0))); rboot=ece(weights @ rs)
    for family in sorted(set(group.family)-{'reliability_aware'}):
        b=group[group.family==family].sort_values(['seed','lesion_id'])
        assert rel[['seed','lesion_id','label_true']].reset_index(drop=True).equals(b[['seed','lesion_id','label_true']].reset_index(drop=True)), (config,family)
        bs=stats(b,ids); bp=float(ece(bs.sum(axis=0))); delta=rpoint-bp
        d=rboot-ece(weights @ bs); lo,hi=np.quantile(d,[.025,.975])
        seedmean=lambda x: float(np.mean([ece(stats(g, np.sort(g.lesion_id.unique())).sum(axis=0)) for _,g in x.groupby('seed')]))
        rows.append(dict(config=config,baseline=family,n_rows=len(b),n_lesions=n,baseline_ece_pooled=bp,reliability_ece_pooled=rpoint,baseline_ece_mean_seed=seedmean(b),reliability_ece_mean_seed=seedmean(rel),delta_reliability_minus_baseline=delta,ci_low=lo,ci_high=hi,B=3000,seed=20261115))
out=pd.DataFrame(rows); out.to_csv(OUT/'comparisons.csv',index=False,float_format='%.10f')
(OUT/'README.md').write_text('# Exploratory ECE comparisons\n\n15 equal-width top-confidence bins. Pooled prediction ECE and mean per-seed ECE are distinct. Paired lesion-cluster percentile bootstrap (B=3000, numpy seed 20261115). Each drawn lesion includes all of its seed predictions. Intervals condition on the evaluated models and do not adjust for selection or multiple comparisons. Baseline/model rankings use held-out test data and are post hoc. No model inference or training.\n\nInput SHA256:\n'+''.join(f'- {p.name}: {hashlib.sha256(p.read_bytes()).hexdigest()}\n' for p in files))
print(out.to_string(index=False))
