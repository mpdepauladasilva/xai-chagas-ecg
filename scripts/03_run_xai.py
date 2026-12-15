"""Main experiment: IG vs Occlusion on the frozen ensemble, per ECG.

Outputs one JSON (metrics) + one NPZ (window maps) per exam in results/xai/per_exam/.
Run in shards on several GPUs: --shard i --n_shards k.
"""
import argparse
import json
import os
import platform
import sys
import zlib

import captum
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas.data import read_signal  # noqa: E402
from xaichagas.model import ClassScore, load_ensemble  # noqa: E402
from xaichagas import xai  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="external/zenodo_7371624/models")
ap.add_argument("--variant", default="all")
ap.add_argument("--sample", default="results/verification/probs_sample.csv")
ap.add_argument("--out", default="results/xai")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--n_shards", type=int, default=1)
ap.add_argument("--tau", type=float, default=0.71)
ap.add_argument("--tau_sens", type=float, default=0.60)
ap.add_argument("--ig_steps", type=int, default=64)
ap.add_argument("--n_random", type=int, default=20)
ap.add_argument("--n_real", type=int, default=5)
ap.add_argument("--levels", default="0.01,0.03,0.05")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
pe_dir = os.path.join(a.out, "per_exam")
os.makedirs(pe_dir, exist_ok=True)
# cuDNN autotuning: max |Δ| between modes <= 1e-6 on the attributions (scripts/bench_cudnn.py), ~25% faster
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
LEVELS = [float(v) for v in a.levels.split(",")]
dev = torch.device(a.device)

ens, dirs = load_ensemble(a.models, dev, a.variant)
scores = {c: ClassScore(ens, c).eval() for c in (0, 1)}
sample = pd.read_csv(a.sample).sort_values(["rank_in_label", "chagas"]).reset_index(drop=True)  # pilot first
sample = sample.iloc[a.shard::a.n_shards]
if a.limit:
    sample = sample.head(a.limit)

with open(os.path.join(a.out, f"env_shard{a.shard}.json"), "w") as f:
    json.dump({"torch": torch.__version__, "captum": captum.__version__, "python": platform.python_version(),
               "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               "args": vars(a), "n_members": len(dirs)}, f, indent=2)


def seed_for(*parts) -> int:
    return zlib.crc32("|".join(map(str, (a.seed,) + parts)).encode())


def explain(score, x_np, order_first):
    """Both maps for one input. Order of methods alternates between patients (cost fairness)."""
    xt = torch.from_numpy(x_np)[None].to(dev)
    out = {}
    for m in order_first:
        if m == "ig":
            attr, delta, dt = xai.ig_map(score, xt, n_steps=a.ig_steps, internal_batch_size=64)
            out["ig"] = xai.to_windows(attr); out["ig_delta"] = delta; out["t_ig"] = dt
            out["ig_sum"] = float(attr.sum())
        else:
            w, dt = xai.occlusion_map(score, xt, perturbations_per_eval=128)
            out["occ"] = w; out["t_occ"] = dt
    return out


def degradation(score_model, x, maps, elig, start, end, perms):
    """D(q) curves and normalised areas for every ordering x reference."""
    res = {}
    for ref_kind in ("zero", "median"):
        ref = xai.reference_values(x, start, end, ref_kind)
        orders = {"ig_signed": xai.rank_windows(maps["ig"], elig),
                  "occ_signed": xai.rank_windows(maps["occ"], elig),
                  "ig_abs": xai.rank_windows(maps["ig"], elig, use_abs=True),
                  "occ_abs": xai.rank_windows(maps["occ"], elig, use_abs=True)}
        inputs, keys = [], []
        for k, o in orders.items():
            inputs += xai.degradation_inputs(x, o, ref, start, end); keys.append(k)
        for r, o in enumerate(perms):
            inputs += xai.degradation_inputs(x, o, ref, start, end); keys.append(f"rand{r}")
        s = xai.batched_scores(score_model, inputs, dev).reshape(len(keys), len(xai.Q_LEVELS))
        D = s[:, :1] - s  # s_c(x) - s_c(M(q,x)); q=0 column is 0
        A = np.array([xai.auc_degradation(d) for d in D])
        rand_A = A[len(orders):]
        r = {"D": {k: D[i].tolist() for i, k in enumerate(keys[:len(orders)])},
             "D_rand_mean": D[len(orders):].mean(0).tolist(), "A_rand_mean": float(rand_A.mean()),
             "A_rand_sd": float(rand_A.std(ddof=1))}
        for i, k in enumerate(keys[:len(orders)]):
            r[f"A_{k}"] = float(A[i]); r[f"F_{k}"] = float(A[i] - rand_A.mean())
        res[ref_kind] = r
    return res


# warm-up (excluded from timing)
x0 = read_signal(sample.iloc[0].record)
explain(scores[1], x0, ["ig", "occ"])

for i, (_, row) in enumerate(sample.iterrows()):
    fn = os.path.join(pe_dir, f"{int(row.exam_id)}.json")
    if os.path.exists(fn):
        continue
    x = read_signal(row.record)
    start, end = int(row.start), int(row.end)
    elig = xai.eligible_mask(start, end)
    n_elig = int(elig.sum())
    with torch.no_grad():
        p = float(ens(torch.from_numpy(x)[None].to(dev)).item())
    c = int(p > a.tau)
    c_sens = int(p > a.tau_sens)
    score = scores[c]
    order = ["ig", "occ"] if (int(row.rank_in_label) + int(row.chagas)) % 2 == 0 else ["occ", "ig"]

    maps = explain(score, x, order)
    s_x = float(score(torch.from_numpy(x)[None].to(dev)).item())
    s_b = float(score(torch.zeros(1, 12, 4096, device=dev)).item())
    rec = dict(exam_id=int(row.exam_id), patient_id=int(row.patient_id), chagas=int(row.chagas),
               pilot=bool(row.pilot), p=p, c=c, c_sens=c_sens, start=start, end=end, n_elig=n_elig,
               s_x=s_x, s_b=s_b, ig_delta=maps["ig_delta"], ig_sum=maps["ig_sum"],
               t_ig=maps["t_ig"], t_occ=maps["t_occ"], method_order="-".join(order),
               occ_sum=float(maps["occ"].sum()))
    if maps["ig_delta"] > 1e-3:  # convergence analysis, main maps kept at 64 steps
        attr128, d128, t128 = xai.ig_map(score, torch.from_numpy(x)[None].to(dev), n_steps=128, internal_batch_size=64)
        w128 = xai.to_windows(attr128)
        rec.update(ig128_delta=d128, t_ig128=t128,
                   ig64_vs_128_spearman=xai.spearman_stability(maps["ig"], w128, elig))

    # random orderings shared by the two methods (and the two references)
    rng = np.random.default_rng(seed_for(row.exam_id, "perm"))
    elig_idx = np.flatnonzero(elig.reshape(-1))
    perms = [rng.permutation(elig_idx) for _ in range(a.n_random)]
    rec["degradation"] = degradation(score, x, maps, elig, start, end, perms)
    if c_sens != c:  # threshold-sensitivity: explained class flips -> maps change sign (s_{1-c} = 1 - s_c)
        flipped = {"ig": -maps["ig"], "occ": -maps["occ"]}
        rec["degradation_tau_sens"] = degradation(scores[c_sens], x, flipped, elig, start, end, perms)

    # robustness
    rob = []
    for kind in ("gaussian", "wander"):
        for lvl in LEVELS:
            for r in range(a.n_real):
                sd = seed_for(row.exam_id, kind, lvl, r)
                xp = xai.perturb(x, start, end, kind, lvl, np.random.default_rng(sd))
                with torch.no_grad():
                    pp = float(ens(torch.from_numpy(xp)[None].to(dev)).item())
                mp = explain(score, xp, order)  # same perturbed input for both explainers, class c fixed
                rob.append(dict(kind=kind, level=lvl, real=r, seed=int(sd), p=pp,
                                class_changed=int(pp > a.tau) != c, class_changed_sens=int(pp > a.tau_sens) != c_sens,
                                rho_ig=xai.spearman_stability(maps["ig"], mp["ig"], elig),
                                rho_occ=xai.spearman_stability(maps["occ"], mp["occ"], elig),
                                t_ig=mp["t_ig"], t_occ=mp["t_occ"], ig_delta=mp["ig_delta"]))
    rec["robustness"] = rob
    np.savez_compressed(os.path.join(pe_dir, f"{int(row.exam_id)}.npz"), ig=maps["ig"], occ=maps["occ"],
                        elig=elig, x=x)
    with open(fn, "w") as f:
        json.dump(rec, f)
    print(f"[shard {a.shard}] {i + 1}/{len(sample)} exam={row.exam_id} y={row.chagas} p={p:.3f} "
          f"delta={maps['ig_delta']:.2e} t_ig={maps['t_ig']:.2f}s t_occ={maps['t_occ']:.2f}s "
          f"F_ig={rec['degradation']['zero']['F_ig_signed']:.3f} F_occ={rec['degradation']['zero']['F_occ_signed']:.3f}",
          flush=True)
