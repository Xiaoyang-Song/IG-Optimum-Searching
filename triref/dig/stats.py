"""Small statistics helpers: seed-level confidence intervals and rank agreement."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats as sps


def mean_ci(vals, level=0.95):
    """Mean and t-interval half-width across independent replications (seeds)."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(v[0]), float("nan"), 1
    h = sps.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(h), n


def spearman_rows(A, B):
    """Row-wise Spearman correlation between A and B (n, d); NaN for constant rows."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    ra = np.apply_along_axis(sps.rankdata, 1, A)
    rb = np.apply_along_axis(sps.rankdata, 1, B)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(1) / den


def cosine_rows(A, B, eps=1e-12):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + eps)


def auroc(scores, labels):
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def summarize_table(per_seed):
    """{method: {metric: [values over seeds]}} -> {method: {metric: [mean, ci, n]}}."""
    return {m: {k: mean_ci(v) for k, v in d.items()} for m, d in per_seed.items()}


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv)
