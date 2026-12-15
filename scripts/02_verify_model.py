"""Verification step: per-exam and per-member probabilities, equivalence with the original evaluate.py path,
weight hashes and an AUROC sanity check on held-apart CODE-15% patients."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas.data import read_signal  # noqa: E402
from xaichagas.model import load_ensemble, sha256  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="external/zenodo_7371624/models")
ap.add_argument("--sel", default="results/selection")
ap.add_argument("--out", default="results/verification")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cudnn.deterministic = True

ens, dirs = load_ensemble(a.models, a.device)
meta = {"n_members": len(dirs), "members": [os.path.relpath(d, a.models) for d in dirs],
        "sha256": {os.path.relpath(d, a.models): sha256(os.path.join(d, "model.pth")) for d in dirs},
        "torch": torch.__version__, "device": torch.cuda.get_device_name(a.device) if "cuda" in a.device else "cpu"}


@torch.no_grad()
def predict(records, bs=64):
    P = []
    for i in range(0, len(records), bs):
        xb = torch.from_numpy(np.stack([read_signal(r) for r in records[i:i + bs]])).to(a.device)
        # original evaluate.py path: model(traces) -> torch.nn.Sigmoid(), member by member
        member = torch.stack([torch.nn.Sigmoid()(m(xb)).flatten() for m in ens.members], 1)
        wrapped = ens(xb)
        assert torch.allclose(member.mean(1), wrapped, atol=1e-6), "ensemble wrapper != original path"
        P.append(member.cpu().numpy())
    return np.concatenate(P)


res = {}
for name in ("sample", "auroc_check"):
    df = pd.read_csv(os.path.join(a.sel, f"{name}.csv"))
    pm = predict(df.record.tolist())
    df["p"] = pm.mean(1)
    for j in range(pm.shape[1]):
        df[f"p_m{j:02d}"] = pm[:, j]
    df.to_csv(os.path.join(a.out, f"probs_{name}.csv"), index=False)
    r = {"n": int(len(df)), "n_pos": int(df.chagas.sum()),
         "auroc_ensemble": float(roc_auc_score(df.chagas, df.p)),
         "auroc_members": [float(roc_auc_score(df.chagas, pm[:, j])) for j in range(pm.shape[1])]}
    for tau in (0.71, 0.60, 0.5):
        pred = (df.p > tau).astype(int)
        tp = int(((pred == 1) & (df.chagas == 1)).sum()); fn = int(((pred == 0) & (df.chagas == 1)).sum())
        tn = int(((pred == 0) & (df.chagas == 0)).sum()); fp = int(((pred == 1) & (df.chagas == 0)).sum())
        r[f"tau_{tau}"] = dict(tp=tp, fn=fn, tn=tn, fp=fp, sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1))
    res[name] = r
meta["results"] = res
with open(os.path.join(a.out, "verification.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "auroc_members"} for k, v in res.items()}, indent=2))
