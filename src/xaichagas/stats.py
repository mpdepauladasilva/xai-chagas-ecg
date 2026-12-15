"""Paired patient-level bootstrap."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, stat=np.mean, n_boot=2000, alpha=0.05, seed=42):
    """Percentile CI resampling patients (rows). NaNs are dropped first (denominator reported)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return dict(n=0, est=np.nan, lo=np.nan, hi=np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(n=int(n), est=float(stat(v)), lo=float(lo), hi=float(hi))


def paired_diff_ci(a, b, **kw):
    """CI of mean(a - b) over patients where both are defined (pairing preserved)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    r = bootstrap_ci(a[ok] - b[ok], **kw)
    r["n_total"] = int(a.size)
    return r


def frac_positive_ci(values, **kw):
    """Fraction of patients with value > 0 (sign consistency), with bootstrap CI."""
    return bootstrap_ci(np.asarray(values, float), stat=lambda v: float(np.mean(v > 0)), **kw)
