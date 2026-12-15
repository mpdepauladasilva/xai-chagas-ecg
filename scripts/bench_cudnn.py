"""Timing/consistency check: cudnn deterministic vs benchmark for IG and Occlusion maps (one ECG)."""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas import xai  # noqa: E402
from xaichagas.data import read_signal  # noqa: E402
from xaichagas.model import ClassScore, load_ensemble  # noqa: E402

dev = torch.device("cuda:0")
ens, _ = load_ensemble("external/zenodo_7371624/models", dev, "all")
s = ClassScore(ens, 1)
row = pd.read_csv("results/verification/probs_sample.csv").iloc[0]
x = torch.from_numpy(read_signal(row.record))[None].to(dev)
el = xai.eligible_mask(int(row.start), int(row.end))
out = {}
for mode in ("deterministic", "benchmark"):
    torch.backends.cudnn.deterministic = mode == "deterministic"
    torch.backends.cudnn.benchmark = mode == "benchmark"
    for ppe, ibs in ((64, 32), (128, 64)):
        xai.ig_map(s, x, internal_batch_size=ibs); xai.occlusion_map(s, x, ppe)  # warm-up / autotune
        a, d, ti = xai.ig_map(s, x, internal_batch_size=ibs)
        w, to = xai.occlusion_map(s, x, ppe)
        out[(mode, ppe)] = (xai.to_windows(a), w)
        print(f"{mode:13s} ppe={ppe} ibs={ibs}: IG {ti:.2f}s (delta {d:.1e})  Occ {to:.2f}s", flush=True)
ref = out[("deterministic", 64)]
for k, (ig, oc) in out.items():
    print(k, "max|dIG|", np.abs(ig - ref[0]).max(), "max|dOcc|", np.abs(oc - ref[1]).max(),
          "rho", xai.spearman_stability(ig, ref[0], el), xai.spearman_stability(oc, ref[1], el))
