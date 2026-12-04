"""Evaluation metrics used in the paper (from Cell 17 of the notebook).

metrics(y, p_tumor, clusters) returns accuracy with a Wilson 95% interval, sensitivity,
specificity, AUC (with a scan-cluster bootstrap interval when clusters are given),
weighted F1, MCC, Cohen's kappa and the number of errors. It also works when only one
class is present (for example Figshare, which has tumor images only).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, cohen_kappa_score


def wilson(k, n, z=1.959964):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cluster_boot_auc(y, s, clusters, B=1000, seed=0):
    """Percentile AUC interval resampling whole clusters (scan clusters or patients)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.where(inv == j)[0] for j in range(len(uniq))]
    out = []
    for _ in range(B):
        ix = np.concatenate([idx_by[j] for j in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[ix])) == 2:
            out.append(roc_auc_score(y[ix], s[ix]))
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (np.nan, np.nan)


def metrics(y, p_tumor, clusters=None, thr=0.5):
    """All metrics for binary tumor (1) / no tumor (0) predictions."""
    y = np.asarray(y).astype(int)
    s = np.asarray(p_tumor, float)
    yp = (s >= thr).astype(int)
    n = len(y)
    k = int((yp == y).sum())
    lo, hi = wilson(k, n)
    two = len(np.unique(y)) == 2
    tp = int(((yp == 1) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    P, N = int((y == 1).sum()), int((y == 0).sum())
    m = dict(n=n, n_tumor=P, n_no_tumor=N, accuracy=k / n, acc_lo=lo, acc_hi=hi,
             sensitivity=tp / P if P else np.nan, specificity=tn / N if N else np.nan,
             auc=roc_auc_score(y, s) if two else np.nan,
             f1_weighted=f1_score(y, yp, average="weighted", zero_division=0),
             mcc=matthews_corrcoef(y, yp) if two else np.nan,
             kappa=cohen_kappa_score(y, yp) if two else np.nan,
             n_errors=n - k)
    if two and clusters is not None:
        m["auc_lo"], m["auc_hi"] = cluster_boot_auc(y, s, np.asarray(clusters))
    return m
