"""Attributions (Captum IG / Occlusion) at the window level, degradation fidelity and robustness."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from captum.attr import IntegratedGradients, Occlusion
from scipy.integrate import trapezoid
from scipy.stats import spearmanr

WIN = 64
N_WIN = 4096 // WIN  # 64 windows per lead -> 12 x 64 = 768
Q_LEVELS = (0.0, 0.05, 0.10, 0.20, 0.30)


# ----------------------------------------------------------------------------- grid
def eligible_mask(start: int, end: int, n_leads: int = 12) -> np.ndarray:
    """(12, 64) bool: window intersects the useful (non-padded) region [start, end)."""
    k = np.arange(N_WIN)
    ok = (k * WIN < end) & ((k + 1) * WIN > start)
    return np.repeat(ok[None, :], n_leads, axis=0)


def to_windows(attr: np.ndarray) -> np.ndarray:
    """Sum per-sample attributions (12, 4096) inside non-overlapping 64-sample windows -> (12, 64)."""
    return attr.reshape(attr.shape[0], N_WIN, WIN).sum(-1)


def rank_windows(win_attr: np.ndarray, elig: np.ndarray, use_abs: bool = False) -> np.ndarray:
    """Flat indices (lead*64+k) of eligible windows, decreasing (signed or |.|) attribution.
    Ties are broken by grid position (stable sort over grid order)."""
    flat = win_attr.reshape(-1)
    idx = np.flatnonzero(elig.reshape(-1))
    v = np.abs(flat[idx]) if use_abs else flat[idx]
    return idx[np.argsort(-v, kind="stable")]


# ----------------------------------------------------------------------------- explainers
def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def ig_map(score_model, x: torch.Tensor, n_steps=64, internal_batch_size=32):
    """x: (1, 12, 4096). Returns per-sample attributions (12, 4096), completeness |delta|, seconds."""
    ig = IntegratedGradients(score_model)
    _sync(x.device)
    t0 = time.perf_counter()
    attr, delta = ig.attribute(x, baselines=torch.zeros_like(x), n_steps=n_steps, method="gausslegendre",
                               internal_batch_size=internal_batch_size, return_convergence_delta=True)
    _sync(x.device)
    dt = time.perf_counter() - t0
    return attr[0].detach().cpu().double().numpy(), float(delta.abs().item()), dt


def occlusion_map(score_model, x: torch.Tensor, perturbations_per_eval=64):
    """One lead x 64 samples, stride 64, zero baseline. Returns window values (12, 64) = s(x)-s(x\\W), seconds."""
    occ = Occlusion(score_model)
    _sync(x.device)
    t0 = time.perf_counter()
    attr = occ.attribute(x, sliding_window_shapes=(1, WIN), strides=(1, WIN), baselines=0.0,
                         perturbations_per_eval=perturbations_per_eval)
    _sync(x.device)
    dt = time.perf_counter() - t0
    a = attr[0].detach().cpu().double().numpy()
    return a.reshape(12, N_WIN, WIN).mean(-1), dt


# ----------------------------------------------------------------------------- masking / degradation
def reference_values(x: np.ndarray, start: int, end: int, kind: str) -> np.ndarray:
    if kind == "zero":
        return np.zeros(x.shape[0], dtype=x.dtype)
    if kind == "median":
        return np.median(x[:, start:end], axis=1).astype(x.dtype)
    raise ValueError(kind)


def apply_mask(x: np.ndarray, flat_windows, ref: np.ndarray, start: int, end: int) -> np.ndarray:
    """Replace the useful part of each window by the per-lead reference; padding stays untouched."""
    y = x.copy()
    for fw in flat_windows:
        lead, k = divmod(int(fw), N_WIN)
        s, e = max(k * WIN, start), min((k + 1) * WIN, end)
        if e > s:
            y[lead, s:e] = ref[lead]
    return y


def n_removed(q: float, n_elig: int) -> int:
    return int(math.ceil(q * n_elig - 1e-12))


def degradation_inputs(x, order, ref, start, end, qs=Q_LEVELS):
    n = len(order)
    return [apply_mask(x, order[:n_removed(q, n)], ref, start, end) for q in qs]


def auc_degradation(D: np.ndarray, qs=Q_LEVELS) -> float:
    """Normalised trapezoidal area of D(q) on [0, 0.30]."""
    return float(trapezoid(D, qs) / (qs[-1] - qs[0]))


@torch.no_grad()
def batched_scores(score_model, arrays, device, bs=64) -> np.ndarray:
    out = []
    for i in range(0, len(arrays), bs):
        xb = torch.from_numpy(np.stack(arrays[i:i + bs])).to(device)
        out.append(score_model(xb).double().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- perturbations
def perturb(x: np.ndarray, start: int, end: int, kind: str, level: float, rng: np.random.Generator,
            fs: int = 400, f_wander: float = 0.3) -> np.ndarray:
    """Additive perturbation with RMS = level * RMS(useful signal) per lead; zero on padded borders."""
    y = x.copy()
    seg = x[:, start:end].astype(np.float64)
    rms = np.sqrt(np.mean(seg ** 2, axis=1))  # (12,)
    L = end - start
    if kind == "gaussian":
        noise = rng.standard_normal((x.shape[0], L)) * (level * rms)[:, None]
    elif kind == "wander":
        t = np.arange(L) / fs
        phase = rng.uniform(0, 2 * np.pi, size=(x.shape[0], 1))
        noise = (level * rms * np.sqrt(2))[:, None] * np.sin(2 * np.pi * f_wander * t[None, :] + phase)
    else:
        raise ValueError(kind)
    y[:, start:end] = (seg + noise).astype(x.dtype)
    return y


def spearman_stability(a: np.ndarray, b: np.ndarray, elig: np.ndarray) -> float:
    """Spearman (average ranks for ties) on eligible windows; NaN when either map is constant."""
    u, v = a[elig], b[elig]
    if np.ptp(u) == 0 or np.ptp(v) == 0:
        return float("nan")
    return float(spearmanr(u, v).statistic)
