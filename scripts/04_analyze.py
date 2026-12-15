"""Aggregate per-exam results: fidelity, robustness, cost, completeness, IG/Occlusion agreement.
Produces results/summary.json, results/tables/*.csv and results/figures/*.png for the pilot (20) and full (80) sets."""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas import xai  # noqa: E402
from xaichagas.data import LEADS  # noqa: E402
from xaichagas.stats import bootstrap_ci, frac_positive_ci, paired_diff_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--xai", default="results/xai/per_exam")
ap.add_argument("--out", default="results")
ap.add_argument("--n_boot", type=int, default=2000)
a = ap.parse_args()
FIG, TAB = os.path.join(a.out, "figures"), os.path.join(a.out, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
Q = np.array(xai.Q_LEVELS)
C_IG, C_OCC, C_RND = "#1f6fb4", "#d1495b", "#7f7f7f"

recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.xai, "*.json")))]
if not recs:
    sys.exit("no per-exam results")
BK = dict(n_boot=a.n_boot)


def ci_str(r, fmt="{:.3f}"):
    return f"{fmt.format(r['est'])} [{fmt.format(r['lo'])}, {fmt.format(r['hi'])}] (n={r['n']})"


def topk_jaccard(u, v, elig, frac=0.10):
    idx = np.flatnonzero(elig.reshape(-1))
    k = max(1, int(np.ceil(frac * idx.size)))
    a_ = set(xai.rank_windows(u, elig)[:k]); b_ = set(xai.rank_windows(v, elig)[:k])
    return len(a_ & b_) / len(a_ | b_)


def analyze(sub, tag):
    S = {"n_patients": len(sub), "by_label": pd.Series([r["chagas"] for r in sub]).value_counts().to_dict(),
         "by_pred_class_tau071": pd.Series([r["c"] for r in sub]).value_counts().to_dict(),
         "by_pred_class_tau060": pd.Series([r["c_sens"] for r in sub]).value_counts().to_dict()}
    # ---------------- completeness
    d = np.array([r["ig_delta"] for r in sub]); gap = np.array([abs(r["s_x"] - r["s_b"]) for r in sub])
    S["completeness"] = dict(median=float(np.median(d)), max=float(d.max()), frac_gt_1e3=float(np.mean(d > 1e-3)),
                             n_gt_1e3=int(np.sum(d > 1e-3)), median_rel=float(np.median(d / np.maximum(gap, 1e-12))))
    c128 = [r for r in sub if "ig128_delta" in r]
    if c128:
        S["completeness"]["n_rerun_128"] = len(c128)
        S["completeness"]["median_delta_128"] = float(np.median([r["ig128_delta"] for r in c128]))
        S["completeness"]["frac_128_le_1e3"] = float(np.mean([r["ig128_delta"] <= 1e-3 for r in c128]))
        S["completeness"]["median_rho_64_vs_128"] = float(np.nanmedian([r["ig64_vs_128_spearman"] for r in c128]))
    # ---------------- fidelity
    fid = {}
    rows = []
    for tau_key, deg_key in (("tau071", "degradation"), ("tau060", "degradation_tau_sens")):
        for ref in ("zero", "median"):
            for kind in ("signed", "abs"):
                deg = [r.get(deg_key, r["degradation"])[ref] if tau_key == "tau060" else r["degradation"][ref] for r in sub]
                Fi = np.array([g[f"F_ig_{kind}"] for g in deg]); Fo = np.array([g[f"F_occ_{kind}"] for g in deg])
                k = f"{tau_key}/{ref}/{kind}"
                fid[k] = dict(F_ig=bootstrap_ci(Fi, **BK), F_occ=bootstrap_ci(Fo, **BK),
                              diff_occ_minus_ig=paired_diff_ci(Fo, Fi, **BK),
                              frac_ig_pos=frac_positive_ci(Fi, **BK), frac_occ_pos=frac_positive_ci(Fo, **BK),
                              A_rand=bootstrap_ci([g["A_rand_mean"] for g in deg], **BK))
                rows.append(dict(set=tag, tau=tau_key, reference=ref, ordering=kind,
                                 F_IG=ci_str(fid[k]["F_ig"]), F_Occ=ci_str(fid[k]["F_occ"]),
                                 diff_Occ_minus_IG=ci_str(fid[k]["diff_occ_minus_ig"]),
                                 pct_IG_gt0=f"{100 * fid[k]['frac_ig_pos']['est']:.0f}%",
                                 pct_Occ_gt0=f"{100 * fid[k]['frac_occ_pos']['est']:.0f}%"))
    S["fidelity"] = fid
    pd.DataFrame(rows).to_csv(os.path.join(TAB, f"fidelity_{tag}.csv"), index=False)
    # by explained class (descriptive)
    S["fidelity_by_class"] = {}
    for c in (0, 1):
        g = [r["degradation"]["zero"] for r in sub if r["c"] == c]
        if g:
            S["fidelity_by_class"][f"c={c}"] = dict(
                n=len(g), F_ig=float(np.mean([x["F_ig_signed"] for x in g])),
                F_occ=float(np.mean([x["F_occ_signed"] for x in g])))
    # curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ref in zip(axs, ("zero", "median")):
        for key, col, lab in (("ig_signed", C_IG, "IG"), ("occ_signed", C_OCC, "Occlusion")):
            D = np.array([r["degradation"][ref]["D"][key] for r in sub])
            m = D.mean(0); se = D.std(0, ddof=1) / np.sqrt(len(D))
            ax.plot(Q * 100, m, "-o", color=col, label=lab, lw=2); ax.fill_between(Q * 100, m - 1.96 * se, m + 1.96 * se, color=col, alpha=.15)
        R = np.array([r["degradation"][ref]["D_rand_mean"] for r in sub]); m = R.mean(0)
        ax.plot(Q * 100, m, "--s", color=C_RND, label="Aleatório (20 perm.)", lw=1.5)
        ax.axhline(0, color="k", lw=.5); ax.set_xlabel("Janelas mascaradas (%)")
        ax.set_title(f"Referência de mascaramento: {'zero' if ref == 'zero' else 'mediana por derivação'}")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel(r"$D_m(q)=s_c(x)-s_c(M_m(q,x))$"); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"degradation_{tag}.png"), dpi=200); plt.close(fig)
    # ---------------- robustness
    rob_rows = []
    for r in sub:
        for e in r["robustness"]:
            rob_rows.append(dict(exam_id=r["exam_id"], **e))
    R = pd.DataFrame(rob_rows)
    rob = {}
    tab = []
    for (kind, lvl), g in R.groupby(["kind", "level"]):
        valid = g[~g.class_changed]
        per_pat = valid.groupby("exam_id")[["rho_ig", "rho_occ"]].mean()  # patient-level aggregation first
        all_pat = g.groupby("exam_id")[["rho_ig", "rho_occ"]].mean()
        key = f"{kind}/{lvl}"
        rob[key] = dict(class_change_rate=float(g.class_changed.mean()),
                        class_change_rate_tau060=float(g.class_changed_sens.mean()),
                        n_patients_with_change=int(g.groupby("exam_id").class_changed.any().sum()),
                        n_valid_comparisons=int(valid[["rho_ig", "rho_occ"]].notna().all(1).sum()),
                        n_total_comparisons=int(len(g)),
                        n_undefined_ig=int(valid.rho_ig.isna().sum()), n_undefined_occ=int(valid.rho_occ.isna().sum()),
                        rho_ig=bootstrap_ci(per_pat.rho_ig, **BK), rho_occ=bootstrap_ci(per_pat.rho_occ, **BK),
                        diff_occ_minus_ig=paired_diff_ci(per_pat.rho_occ, per_pat.rho_ig, **BK),
                        diff_all_inputs=paired_diff_ci(all_pat.rho_occ, all_pat.rho_ig, **BK))
        tab.append(dict(set=tag, noise=kind, level=lvl, class_change=f"{100 * rob[key]['class_change_rate']:.1f}%",
                        valid=f"{rob[key]['n_valid_comparisons']}/{rob[key]['n_total_comparisons']}",
                        rho_IG=ci_str(rob[key]["rho_ig"]), rho_Occ=ci_str(rob[key]["rho_occ"]),
                        diff_Occ_minus_IG=ci_str(rob[key]["diff_occ_minus_ig"])))
    S["robustness"] = rob
    pd.DataFrame(tab).to_csv(os.path.join(TAB, f"robustness_{tag}.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, kind, title in zip(axs, ("gaussian", "wander"), ("Ruído gaussiano", "Deriva de linha de base 0,3 Hz")):
        lv = sorted(R.level.unique())
        for m_, col, lab in (("rho_ig", C_IG, "IG"), ("rho_occ", C_OCC, "Occlusion")):
            est = [rob[f"{kind}/{l}"][m_] for l in lv]
            ax.errorbar(np.array(lv) * 100, [e["est"] for e in est],
                        yerr=[[e["est"] - e["lo"] for e in est], [e["hi"] - e["est"] for e in est]],
                        fmt="-o", color=col, label=lab, capsize=3, lw=2)
        ax.set_title(title); ax.set_xlabel("Nível (% do RMS útil)"); ax.set_xticks(np.array(lv) * 100)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Spearman (original vs perturbado)"); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"robustness_{tag}.png"), dpi=200); plt.close(fig)
    # ---------------- cost
    ti = np.array([r["t_ig"] for r in sub]); to = np.array([r["t_occ"] for r in sub])
    S["cost"] = dict(ig_median=float(np.median(ti)), ig_iqr=[float(np.percentile(ti, 25)), float(np.percentile(ti, 75))],
                     occ_median=float(np.median(to)), occ_iqr=[float(np.percentile(to, 25)), float(np.percentile(to, 75))],
                     diff_occ_minus_ig=paired_diff_ci(to, ti, **BK),
                     ratio_occ_over_ig=bootstrap_ci(to / ti, stat=np.median, **BK),
                     all_maps_ig_median=float(np.median(ti.tolist() + R.t_ig.tolist())),
                     all_maps_occ_median=float(np.median(to.tolist() + R.t_occ.tolist())))
    # ---------------- IG vs Occlusion agreement on the original ECG
    agr = []
    for r in sub:
        z = np.load(os.path.join(a.xai, f"{r['exam_id']}.npz"))
        agr.append(dict(exam_id=r["exam_id"], rho=xai.spearman_stability(z["ig"], z["occ"], z["elig"]),
                        jacc10=topk_jaccard(z["ig"], z["occ"], z["elig"]),
                        F_diff=r["degradation"]["zero"]["F_occ_signed"] - r["degradation"]["zero"]["F_ig_signed"]))
    A = pd.DataFrame(agr)
    S["agreement"] = dict(rho=bootstrap_ci(A.rho, **BK), jaccard_top10=bootstrap_ci(A.jacc10, **BK))
    A.to_csv(os.path.join(TAB, f"agreement_{tag}.csv"), index=False)
    # lead-level mass of positive evidence (descriptive)
    lead_mass = {"ig": np.zeros(12), "occ": np.zeros(12)}
    for r in sub:
        z = np.load(os.path.join(a.xai, f"{r['exam_id']}.npz"))
        for m_ in ("ig", "occ"):
            w = np.clip(z[m_], 0, None); lead_mass[m_] += w.sum(1) / max(w.sum(), 1e-12)
    S["lead_share_positive_evidence"] = {m_: dict(zip(LEADS, (v / len(sub)).round(4).tolist())) for m_, v in lead_mass.items()}
    return S, A


def examples(sub, A, tag):
    """Most concordant and most discordant ECG (by Spearman IG vs Occ) with window maps."""
    A = A.dropna(subset=["rho"]).sort_values("rho")
    picks = [("discordante", int(A.iloc[0].exam_id)), ("concordante", int(A.iloc[-1].exam_id))]
    for name, eid in picks:
        r = next(x for x in sub if x["exam_id"] == eid)
        z = np.load(os.path.join(a.xai, f"{eid}.npz"))
        x, el = z["x"], z["elig"]
        t = np.arange(4096) / 400
        fig, axs = plt.subplots(12, 1, figsize=(11, 13), sharex=True)
        for l in range(12):
            ax = axs[l]
            ax.plot(t, x[l], color="k", lw=.6)
            lo, hi = x[l].min(), x[l].max(); pad = .05 * (hi - lo + 1e-6)
            for mname, col, row in (("ig", "RdBu_r", 0), ("occ", "PuOr_r", 1)):
                w = np.where(el[l], z[mname][l], np.nan)
                vmax = np.nanmax(np.abs(np.where(el, z[mname], np.nan))) + 1e-12
                y0 = lo - pad if row == 0 else lo - pad - (hi - lo) * .25
                ax.imshow(w[None, :], aspect="auto", cmap=col, vmin=-vmax, vmax=vmax,
                          extent=[0, 4096 / 400, y0 - (hi - lo) * .22, y0], alpha=.9)
            ax.set_ylim(lo - pad - (hi - lo) * .5, hi + pad)
            ax.set_ylabel(LEADS[l], rotation=0, ha="right", va="center"); ax.set_yticks([])
            ax.spines[["top", "right", "left"]].set_visible(False)
        axs[-1].set_xlabel("Tempo (s)")
        fig.suptitle(f"Exame {eid} — exemplo {name}: rótulo={r['chagas']}, p={r['p']:.3f}, classe explicada c={r['c']}; "
                     f"Spearman IG×Occ={A.set_index('exam_id').rho[eid]:.2f}\n"
                     "faixa superior: IG (vermelho = favorece c); faixa inferior: Occlusion (laranja = favorece c)",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"example_{name}_{tag}.png"), dpi=150); plt.close(fig)


summary = {}
for tag, sub in (("pilot20", [r for r in recs if r["pilot"]]), ("full80", recs)):
    if not sub:
        continue
    S, A = analyze(sub, tag)
    examples(sub, A, tag)
    summary[tag] = S
ver = os.path.join(a.out, "verification", "verification.json")
if os.path.exists(ver):
    v = json.load(open(ver))
    summary["model_verification"] = {k: {kk: vv for kk, vv in r.items() if kk != "auroc_members"}
                                     | {"auroc_members_range": [min(r["auroc_members"]), max(r["auroc_members"])]}
                                     for k, r in v["results"].items()}
with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(json.dumps({k: (v.get("completeness"), v.get("cost"), v.get("agreement")) if k != "model_verification" else v
                  for k, v in summary.items()}, indent=1, default=float)[:6000])
