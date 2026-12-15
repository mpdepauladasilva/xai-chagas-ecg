"""Infrastructure + analytic tests (synthetic inputs only)."""
import os
import sys

import numpy as np
import torch
from captum.attr import IntegratedGradients, Occlusion

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas import xai  # noqa: E402
from xaichagas.data import useful_region  # noqa: E402
from xaichagas.stats import bootstrap_ci, paired_diff_ci  # noqa: E402


class Toy(torch.nn.Module):
    """s = 0.2 + 0.1u + 0.3uv - 0.1w, u,v,w = means of three 64-sample windows of lead 0."""

    def forward(self, x):
        u, v, w = (x[:, 0, i * 64:(i + 1) * 64].mean(-1) for i in range(3))
        return 0.2 + 0.1 * u + 0.3 * u * v - 0.1 * w


def test_analytic_ig_vs_occlusion():
    x = torch.zeros(1, 12, 4096, dtype=torch.float64)
    x[0, 0, :192] = 1.0
    m = Toy()
    ig = IntegratedGradients(m).attribute(x, baselines=0 * x, n_steps=64, method="gausslegendre")
    ig_w = xai.to_windows(ig[0].numpy())[0, :3]
    occ = Occlusion(m).attribute(x, sliding_window_shapes=(1, 64), strides=(1, 64), baselines=0.0)
    occ_w = occ[0].numpy().reshape(12, 64, 64).mean(-1)[0, :3]
    np.testing.assert_allclose(ig_w, [0.25, 0.15, -0.10], atol=1e-9)
    np.testing.assert_allclose(occ_w, [0.40, 0.30, -0.10], atol=1e-9)
    assert abs(ig_w.sum() - 0.30) < 1e-9 and abs(occ_w.sum() - 0.60) < 1e-9


def test_useful_region_and_eligibility():
    x = np.zeros((12, 4096), np.float32)
    x[3, 100:4000] = 1.0
    s, e = useful_region(x)
    assert (s, e) == (100, 4000)
    el = xai.eligible_mask(s, e)
    assert el.sum() == 12 * 62  # windows 0 and 63 are fully padding; window 1 [64,128) intersects
    assert not el[0, 63] and el[0, 1] and not el[0, 0]


def test_masking_keeps_padding_and_ranks_ties_by_position():
    x = np.arange(12 * 4096, dtype=np.float32).reshape(12, 4096) + 1
    ref = np.full(12, -5.0, np.float32)
    y = xai.apply_mask(x, [0], ref, 10, 4096)
    assert np.all(y[0, :10] == x[0, :10]) and np.all(y[0, 10:64] == -5)
    w = np.zeros((12, 64)); w[0, 5] = 2; w[1, 0] = 2
    order = xai.rank_windows(w, np.ones((12, 64), bool))
    assert list(order[:3]) == [5, 64, 0]


def test_degradation_area_and_counts():
    assert xai.n_removed(0.05, 768) == 39 and xai.n_removed(0.0, 768) == 0
    D = np.array([0, .1, .2, .3, .4])
    # trapezoid by hand
    q = np.array(xai.Q_LEVELS)
    ref = sum((q[i + 1] - q[i]) * (D[i] + D[i + 1]) / 2 for i in range(4)) / 0.3
    assert abs(xai.auc_degradation(D) - ref) < 1e-12


def test_perturbations_rms_and_padding():
    rng = np.random.default_rng(0)
    x = np.zeros((12, 4096), np.float32); x[:, 50:4000] = rng.standard_normal((12, 3950))
    for kind in ("gaussian", "wander"):
        y = xai.perturb(x, 50, 4000, kind, 0.05, np.random.default_rng(1))
        d = (y - x).astype(np.float64)
        assert np.all(d[:, :50] == 0) and np.all(d[:, 4000:] == 0)
        ratio = np.sqrt((d[:, 50:4000] ** 2).mean(1)) / np.sqrt((x[:, 50:4000].astype(float) ** 2).mean(1))
        assert np.allclose(ratio, 0.05, rtol=0.1)


def test_spearman_and_bootstrap():
    el = np.ones((12, 64), bool)
    a = np.random.default_rng(0).standard_normal((12, 64))
    assert abs(xai.spearman_stability(a, a, el) - 1) < 1e-12
    assert np.isnan(xai.spearman_stability(a, np.zeros_like(a), el))
    r = bootstrap_ci(np.ones(10))
    assert r["lo"] == r["hi"] == 1
    r = paired_diff_ci([1, 2, np.nan], [0, 0, 0])
    assert r["n"] == 2 and r["n_total"] == 3
