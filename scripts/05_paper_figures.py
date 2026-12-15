"""Figures for the paper: method schematic, annotated ECG cases (with / without Chagas) and group comparison.
Only needs numpy, pandas, matplotlib (reads results/xai/per_exam). Output: paper/figuras/*.pdf|png."""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--xai", default="results/xai/per_exam")
ap.add_argument("--out", default="paper/figuras")
ap.add_argument("--pos", type=int, default=1018325, help="exam with Chagas (label 1, explained class 1)")
ap.add_argument("--neg", type=int, default=4264401, help="exam without Chagas (label 0, explained class 0)")
ap.add_argument("--lang", choices=("pt", "en"), default="pt", help="figure language (en adds the _en suffix)")
ap.add_argument("--summary", default="results/summary.json")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EN = a.lang == "en"
SUF = "_en" if EN else ""
DEC = "." if EN else ","


def T(pt, en):
    """Pick the string for the selected language."""
    return en if EN else pt

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS, WIN = 400, 64
C_IG, C_OCC, C_RND, C_TXT = "#1f6fb4", "#d1495b", "#7f7f7f", "#222222"
C_POS, C_NEG = "#b2182b", "#4d4d4d"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
ARW = dict(arrowstyle="-|>", color=C_TXT, lw=0.9, shrinkA=0, shrinkB=2)
BOX = dict(fc="white", ec="none", alpha=.9, pad=.4)
BR = FuncFormatter(lambda v, _: f"{v:g}".replace(".", DEC))
NL = "\n"


def br(v, d=2):
    """Language decimal separator, no negative zero."""
    out = f"{v:.{d}f}"
    out = out[1:] if out.startswith("-") and float(out[1:]) == 0 else out
    return out.replace(".", DEC)


def brax(ax, x=True, y=True):
    if y:
        ax.yaxis.set_major_formatter(BR)
    if x:
        ax.xaxis.set_major_formatter(BR)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}{SUF}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load(eid):
    r = json.load(open(os.path.join(a.xai, f"{eid}.json")))
    z = np.load(os.path.join(a.xai, f"{eid}.npz"))
    return r, {k: z[k] for k in z.files}


def top_windows(m, el, k, sign=1):
    v = np.where(el, sign * m, -np.inf).ravel()
    idx = np.argsort(-v, kind="stable")[:k]
    return [divmod(int(i), m.shape[1]) for i in idx]


# =============================================================================== 1. method schematic
def method_schematic():
    r, z = load(a.pos)
    x, s, e = z["x"], r["start"], r["end"]
    fig = plt.figure(figsize=(7.16, 2.9))
    W, H, Y0, GAP = 0.18, 0.86, 0.06, 0.0175
    if EN:
        titles = ["1. Data and sample", "2. Frozen" + NL + "classifier", "3. Explainers" + NL + "(Captum)",
                  "4. Paired" + NL + "evaluation", "5. Statistics"]
        bodies = [
            NL.join(["CODE-15% + labels", "PhysioNet 2025", "1 exam/patient (seed 42)",
                     "80 patients (40 + 40)", "12 × 4096 samples, 400 Hz"]),
            NL.join(["15 ResNet1d", "(Jidling et al., 2023)", "p(x) = mean of sigmoids", "c = 1[p > 0.71]",
                     "s_c = c·p + (1−c)(1−p)"]),
            NL.join(["IG: 64 steps,", "Gauss–Legendre", "Occlusion: 1 lead × 160 ms", "zero baseline",
                     "768 windows per ECG"]),
            NL.join(["Fidelity: mask", "5–30% of windows", "Robustness: noise, wander", "(1, 3 and 5% of RMS)",
                     "Cost and completeness"]),
            NL.join(["IG − Occ. difference", "per patient", "paired bootstrap", "(2,000 resamples)", "95% CI"]),
        ]
    else:
        titles = ["1. Dados e amostra", "2. Classificador" + NL + "congelado", "3. Explicadores" + NL + "(Captum)",
                  "4. Avaliação" + NL + "pareada", "5. Estatística"]
        bodies = [
            NL.join(["CODE-15% + rótulos", "PhysioNet 2025", "1 exame/paciente (semente 42)",
                     "80 pacientes (40 com, 40 sem)", "12 × 4096 amostras, 400 Hz"]),
            NL.join(["15 ResNet1d", "(Jidling et al., 2023)", "p(x) = média das sigmoides", "c = 1[p > 0,71]",
                     "s_c = c·p + (1−c)(1−p)"]),
            NL.join(["IG: 64 passos,", "Gauss–Legendre", "Occlusion: 1 deriv. × 160 ms", "referência nula",
                     "768 janelas por ECG"]),
            NL.join(["Fidelidade: mascarar", "5–30% das janelas", "Robustez: ruído e deriva", "(1, 3 e 5% do RMS)",
                     "Custo e completude"]),
            NL.join(["diferença IG − Occ.", "por paciente", "bootstrap pareado", "(2.000 reamostragens)", "IC 95%"]),
        ]
    lefts = [0.01 + i * (W + GAP) for i in range(5)]
    for i, (L, t, b) in enumerate(zip(lefts, titles, bodies)):
        fig.add_artist(FancyBboxPatch((L, Y0), W, H, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, fc="#f4f6f9", ec="#9aa5b1", lw=0.8, zorder=-5))
        fig.text(L + W / 2, Y0 + H - 0.03, t, ha="center", va="top", fontsize=7.5, weight="bold", linespacing=1.1)
        fig.text(L + W / 2, Y0 + 0.025, b, ha="center", va="bottom", fontsize=5.9, linespacing=1.3)
        ax = fig.add_axes([L + 0.014, Y0 + 0.43, W - 0.028, 0.24])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        seg = slice(s + 200, s + 200 + 3 * FS)
        t_ = np.arange(seg.stop - seg.start) / FS
        if i == 0:  # ECG with zero padding
            full = x[1]
            ax.plot(np.arange(4096) / FS, full, color="k", lw=0.35)
            ax.axvspan(0, s / FS, color="#ccd3db", alpha=.8)
            ax.axvspan(e / FS, 4096 / FS, color="#ccd3db", alpha=.8)
            ax.text(s / FS / 2, full.max() * .95, "zeros", ha="center", va="top", fontsize=5.3, color="#555",
                    rotation=90)
            ax.text((e + (4096 - e) / 2) / FS, full.max() * .95, "zeros", ha="center", va="top", fontsize=5.3,
                    color="#555", rotation=90)
            ax.set_xlim(0, 4096 / FS)
        elif i == 1:  # ensemble icon
            for j in range(5):
                ax.add_patch(Rectangle((0.05 + j * 0.035, 0.1 + j * 0.06), 0.4, 0.5, fc="white", ec=C_TXT, lw=.6))
            ax.text(0.25 + 4 * 0.035, 0.35 + 4 * 0.06, "×15", ha="center", va="center", fontsize=7, weight="bold")
            ax.annotate("", xy=(0.95, 0.55), xytext=(0.66, 0.55), arrowprops=ARW)
            ax.text(0.97, 0.55, "p(x)", ha="left", va="center", fontsize=7)
            ax.set_xlim(0, 1.25); ax.set_ylim(0, 1)
        elif i == 2:  # occlusion window + IG strip
            sig = x[1, seg]
            rng_ = np.ptp(sig)
            ax.plot(t_, sig, color="k", lw=0.5)
            k0 = 0.9
            ax.axvspan(k0, k0 + 0.16, color=C_OCC, alpha=.35, lw=0)
            ax.text(k0 + 0.08, sig.max() + .05 * rng_, T("janela ocluída", "occluded window"), ha="center", va="bottom", fontsize=5.3,
                    color=C_OCC)
            g = np.convolve(np.abs(np.gradient(sig)), np.ones(40) / 40, "same")
            ax.imshow(g[None, :], aspect="auto", cmap="Blues",
                      extent=[0, t_[-1], sig.min() - 0.35 * rng_, sig.min() - 0.15 * rng_])
            ax.text(t_[-1] + .05, sig.min() - .25 * rng_, "IG", color=C_IG, fontsize=6, va="center", weight="bold")
            ax.set_ylim(sig.min() - 0.4 * rng_, sig.max() + 0.35 * rng_); ax.set_xlim(0, t_[-1] + .3)
        elif i == 3:  # degradation sketch
            q = np.array([0, 5, 10, 20, 30])
            yi, yr = [0, .23, .29, .31, .32], [0, .02, .03, .06, .09]
            ax.fill_between(q, yr, yi, color=C_IG, alpha=.15, lw=0)
            ax.plot(q, yi, "-o", color=C_IG, ms=2, lw=1)
            ax.plot(q, yr, "--s", color=C_RND, ms=2, lw=.8)
            ax.text(17, .17, "F", color=C_IG, fontsize=8, weight="bold")
            ax.text(31, .32, T("explicador", "explainer"), fontsize=5.3, color=C_IG, va="center")
            ax.text(31, .09, T("acaso", "random"), fontsize=5.3, color=C_RND, va="center")
            ax.set_xlim(0, 46)
        else:  # bootstrap histogram
            v = np.random.default_rng(0).normal(-0.007, 0.005, 3000)
            ax.hist(v, bins=30, color="#9aa5b1")
            lo, hi = np.percentile(v, [2.5, 97.5])
            ax.axvline(lo, color=C_TXT, lw=.7, ls="--"); ax.axvline(hi, color=C_TXT, lw=.7, ls="--")
            ax.text((lo + hi) / 2, ax.get_ylim()[1] * 1.02, T("IC 95%", "95% CI"), ha="center", fontsize=5.5)
    for i in range(4):
        fig.add_artist(FancyArrowPatch((lefts[i] + W + 0.001, Y0 + H * 0.55), (lefts[i + 1] - 0.001, Y0 + H * 0.55),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                       color="#4a5560"))
    save(fig, "esquema_metodo")


# =============================================================================== 2. annotated cases
def case_column(fig, gs_col, eid, title):
    r, z = load(eid)
    x, ig, occ, el = z["x"], z["ig"], z["occ"], z["elig"].astype(bool)
    s, e = r["start"], r["end"]
    t = np.arange(4096) / FS
    mid = (s + e) / 2 / FS
    k5 = int(np.ceil(0.05 * el.sum()))
    top_ig, top_occ = top_windows(ig, el, k5), top_windows(occ, el, k5)
    best_l, best_k = top_ig[0]
    worst_l, worst_k = top_windows(ig, el, 1, sign=-1)[0]
    pos_mass = np.clip(ig, 0, None).sum(1)
    leads = [best_l] + ([worst_l] if worst_l != best_l else [])
    leads += [int(l) for l in np.argsort(-pos_mass) if l not in leads][:3 - len(leads)]
    leads = sorted(leads)
    inner = gs_col.subgridspec(5, 1, height_ratios=[1, 1, 1, 1.35, 1.2], hspace=0.68)

    # --- ECG strips with relevance bands
    first = None
    for row, l in enumerate(leads):
        ax = fig.add_subplot(inner[row], sharex=first)
        first = first or ax
        ax.plot(t[s:e], x[l, s:e], color="k", lw=0.55)
        for (ll, k) in top_ig:
            if ll == l:
                ax.axvspan(k * WIN / FS, (k + 1) * WIN / FS, color=C_IG, alpha=0.22, lw=0)
        for (ll, k) in top_occ:
            if ll == l:
                ax.axvspan(k * WIN / FS, (k + 1) * WIN / FS, ymin=0, ymax=0.07, color=C_OCC, alpha=0.9, lw=0)
        ax.set_ylabel(LEADS[l], rotation=0, ha="right", va="center", fontsize=8, weight="bold")
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlim(s / FS, e / FS)
        if row < 2:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel(T("Tempo (s)", "Time (s)"))
            ax.xaxis.set_major_formatter(BR)
        lo, hi = x[l, s:e].min(), x[l, s:e].max()
        rg = hi - lo
        ax.set_ylim(lo - 0.12 * rg, hi + 1.0 * rg)
        if row == 0:
            ax.set_title(title, loc="left", weight="bold")
        y_text = hi + 0.95 * rg
        if l == best_l:
            tc = (best_k + 0.5) * WIN / FS
            both = (best_l, best_k) in top_occ
            lab = T("janela mais relevante (favorece a classe)", "most relevant window (supports the class)") + NL + (
                T("IG e Occlusion concordam", "IG and Occlusion agree") if both
                else T("só o IG a destaca", "highlighted by IG only"))
            tx = tc + (2.3 if tc < mid else -2.3)
            ax.annotate(lab, xy=(tc, x[l, best_k * WIN:(best_k + 1) * WIN].max()), xytext=(tx, y_text),
                        fontsize=6.2, ha="center", va="top", arrowprops=ARW, bbox=BOX)
            y_text = hi + 0.45 * rg
        if l == worst_l:
            tc = (worst_k + 0.5) * WIN / FS
            tx = tc + (2.3 if tc < mid else -2.3)
            ax.annotate(T("janela que mais desfavorece a classe", "window that most opposes the class"), xy=(tc, x[l, worst_k * WIN:(worst_k + 1) * WIN].max()),
                        xytext=(tx, y_text), fontsize=6.2, ha="center", va="top", color="#444",
                        arrowprops=dict(ARW, color="#444"), bbox=BOX)

    # --- 12-lead heatmaps (IG | Occlusion)
    hm = inner[3].subgridspec(1, 2, wspace=0.08)
    k_el = np.flatnonzero(el[0])
    for j, (m, name, col) in enumerate(((ig, "IG", C_IG), (occ, "Occlusion", C_OCC))):
        ax = fig.add_subplot(hm[j])
        mm = np.where(el, m, np.nan)[:, k_el]
        v = np.nanmax(np.abs(mm))
        ax.imshow(mm, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest",
                  extent=[k_el[0] * WIN / FS, (k_el[-1] + 1) * WIN / FS, 11.5, -0.5])
        ax.set_yticks(range(12)); ax.set_yticklabels(LEADS if j == 0 else [], fontsize=5.5)
        ax.set_title(T(f"Mapa {name}", f"{name} map"), fontsize=7.5, color=col, weight="bold")
        ax.tick_params(axis="x", labelsize=6); ax.set_xlabel(T("Tempo (s)", "Time (s)"), fontsize=6.5)
        ax.xaxis.set_major_formatter(BR)
        bl, bk = top_windows(m, el, 1)[0]
        ax.add_patch(Rectangle((bk * WIN / FS, bl - .5), WIN / FS, 1, fill=False, ec="k", lw=1))
        tx = (bk + 1) * WIN / FS + (1.3 if bk * WIN / FS < mid else -2.6)
        ax.annotate(T("mais relevante", "most relevant"), xy=((bk + (1 if bk * WIN / FS < mid else 0)) * WIN / FS, bl),
                    xytext=(tx, bl + (3.2 if bl < 6 else -3.2)), fontsize=6, ha="center",
                    arrowprops=dict(ARW, lw=.7), bbox=dict(BOX, pad=.25))

    # --- degradation curve of this patient
    ax = fig.add_subplot(inner[4])
    q = np.array([0, 5, 10, 20, 30])
    D = r["degradation"]["zero"]
    ax.plot(q, D["D"]["ig_signed"], "-o", color=C_IG, ms=3, lw=1.4, label="IG")
    ax.plot(q, D["D"]["occ_signed"], "-o", color=C_OCC, ms=3, lw=1.4, label="Occlusion")
    ax.plot(q, D["D_rand_mean"], "--s", color=C_RND, ms=2.5, lw=1, label=T("Acaso", "Random"))
    d5, r5 = D["D"]["ig_signed"][1], D["D_rand_mean"][1]
    ax.annotate(T(f"apagar 5% das janelas do IG:{NL}a saída cai {br(d5)} (acaso: {br(r5)})",
                  f"masking 5% of IG windows:{NL}output drops {br(d5)} (random: {br(r5)})"), xy=(5, d5),
                xytext=(12, d5 * 0.8), va="top", fontsize=6.2, arrowprops=ARW, bbox=BOX)
    ax.set_xlabel(T("Janelas mascaradas (%)", "Masked windows (%)"))
    ax.set_ylabel(T("Queda de $s_c$", "Drop in $s_c$"))
    ax.set_title(T("Fidelidade deste ECG", "Fidelity of this ECG")
                 + f": F$_{{IG}}$ = {br(D['F_ig_signed'])}; F$_{{Occ}}$ = {br(D['F_occ_signed'])}", fontsize=7)
    ax.legend(loc="upper left", fontsize=6, frameon=True, edgecolor="none", framealpha=.9, borderaxespad=0.1)
    ax.set_ylim(min(0, min(D["D_rand_mean"])) - 0.02 * d5, max(max(D["D"]["ig_signed"]), max(D["D"]["occ_signed"])) * 1.45)
    ax.set_xticks(q)
    brax(ax)


def cases_figure():
    fig = plt.figure(figsize=(7.16, 8.4))
    gs = fig.add_gridspec(1, 2, wspace=0.3, bottom=0.08)
    rp = load(a.pos)[0]
    rn = load(a.neg)[0]
    case_column(fig, gs[0], a.pos, T("(a) Com Chagas", "(a) With Chagas") + f" (p = {br(rp['p'])}; c = 1)")
    case_column(fig, gs[1], a.neg, T("(b) Sem Chagas", "(b) Without Chagas") + f" (p = {br(rn['p'])}; c = 0)")
    fig.text(0.5, 0.015,
             T("Faixas azuis: 5% das janelas mais relevantes segundo o IG; marcas vermelhas na base: segundo o Occlusion."
               + NL + "Nos mapas (12 derivações × tempo): vermelho = favorece a classe explicada; azul = desfavorece.",
               "Blue bands: top 5% windows according to IG; red marks at the base: according to Occlusion."
               + NL + "Maps (12 leads × time): red = supports the explained class; blue = opposes it."),
             ha="center", fontsize=6.5, style="italic")
    save(fig, "casos_com_sem_chagas")


# =============================================================================== 3. group comparison
def groups_figure():
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.xai, "*.json")))]
    share = {0: [], 1: []}
    for r in R:
        z = np.load(os.path.join(a.xai, f"{r['exam_id']}.npz"))
        w = np.clip(z["ig"], 0, None)
        share[r["chagas"]].append(w.sum(1) / max(w.sum(), 1e-12))
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.7), gridspec_kw=dict(width_ratios=[2.2, 1, 1.3], wspace=0.45))

    # (a) lead share by label
    ax = axs[0]
    xx = np.arange(12)
    m1, m0 = np.mean(share[1], 0) * 100, np.mean(share[0], 0) * 100
    ax.bar(xx - 0.2, m1, 0.4, color=C_POS, label=T("Com Chagas (n = 40)", "With Chagas (n = 40)"))
    ax.bar(xx + 0.2, m0, 0.4, color=C_NEG, label=T("Sem Chagas (n = 40)", "Without Chagas (n = 40)"))
    ax.set_ylabel(T("Evidência favorável do IG (%)", "Supporting IG evidence (%)"))
    ax.set_title(T("(a) Derivações que sustentam a decisão", "(a) Leads supporting the decision"), loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.2)
    d = m1 - m0
    i_up, i_dn = int(np.argmax(d)), int(np.argmin(d))
    top = max(m1.max(), m0.max())
    ax.annotate(f"{LEADS[i_up]}: +{br(d[i_up], 1)} p.p.{NL}" + T("com Chagas", "with Chagas"),
                xy=(i_up - 0.2, m1[i_up] + .2),
                xytext=(i_up - 1.2, top + 3.5), fontsize=6.2, ha="center", arrowprops=ARW, bbox=BOX)
    ax.annotate(f"{LEADS[i_dn]}: +{br(-d[i_dn], 1)} p.p.{NL}" + T("sem Chagas", "without Chagas"),
                xy=(i_dn + 0.2, m0[i_dn] + .2),
                xytext=(i_dn + 3.2, top + 3.5), fontsize=6.2, ha="center", arrowprops=ARW, bbox=BOX)
    ax.annotate(T(f"III quase não{NL}contribui", f"III barely{NL}contributes"), xy=(2.1, max(m1[2], m0[2]) + .3), xytext=(5.6, 12.5), fontsize=6.2,
                ha="center", arrowprops=ARW, bbox=BOX)
    ax.set_ylim(0, top * 1.85)
    ax.yaxis.set_major_formatter(BR)
    ax.set_xticks(xx); ax.set_xticklabels(LEADS, fontsize=6.3, rotation=45)

    # (b) fidelity by label
    ax = axs[1]
    means = []
    for gi, lab in enumerate((1, 0)):
        for mi, (key, mc) in enumerate((("F_ig_signed", C_IG), ("F_occ_signed", C_OCC))):
            v = np.array([r["degradation"]["zero"][key] for r in R if r["chagas"] == lab])
            pos = gi * 1.0 + (mi - 0.5) * 0.36
            jit = np.random.default_rng(gi * 2 + mi).uniform(-.08, .08, v.size)
            ax.scatter(pos + jit, v, s=4, color=mc, alpha=.45, lw=0)
            ax.errorbar(pos, v.mean(), yerr=1.96 * v.std(ddof=1) / np.sqrt(v.size), fmt="o", color=mc, ms=4,
                        capsize=2, mec="k", mew=.5, zorder=3)
            means.append(v.mean())
    ax.axhline(0, color="k", lw=.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels([T("Com", "With") + NL + "Chagas", T("Sem", "Without") + NL + "Chagas"])
    ax.set_ylabel(T("Ganho de fidelidade F", "Fidelity gain F"))
    ax.set_title(T("(b) Fidelidade", "(b) Fidelity"), loc="left")
    ax.scatter([], [], color=C_IG, label="IG"); ax.scatter([], [], color=C_OCC, label="Occ.")
    ax.legend(frameon=False, loc="lower right", fontsize=6, handletextpad=.1)
    ax.annotate(T("acaso (F = 0)", "random (F = 0)"), xy=(0.45, 0.0), xytext=(0.05, -0.16), fontsize=6, arrowprops=ARW,
                ha="center")
    ax.annotate(f"IG ≈ Occlusion{NL}" + T("nos dois grupos", "in both groups"), xy=(0.82, means[3] + 0.04), xytext=(0.5, 0.52), fontsize=6,
                ha="center", arrowprops=ARW, bbox=BOX)
    ax.set_ylim(-0.22, 0.62)
    ax.yaxis.set_major_formatter(BR)

    # (c) robustness by label (gaussian noise)
    ax = axs[2]
    curves = {}
    for lab, mk in ((1, "o"), (0, "s")):
        for key, mc, ls in (("rho_ig", C_IG, "-"), ("rho_occ", C_OCC, "--")):
            ys = []
            for lvl in (0.01, 0.03, 0.05):
                per = [np.nanmean([e[key] for e in r["robustness"] if e["kind"] == "gaussian" and e["level"] == lvl
                                   and not e["class_changed"]]) for r in R if r["chagas"] == lab]
                ys.append(np.nanmean(per))
            curves[(lab, key)] = ys
            ax.plot([1, 3, 5], ys, ls, marker=mk, color=mc, ms=3, lw=1,
                    label=f"{'IG' if key == 'rho_ig' else 'Occ.'} — "
                          + (T("com", "with") if lab else T("sem", "without")) + " Chagas")
    ax.set_xlabel(T("Ruído gaussiano (% RMS)", "Gaussian noise (% RMS)"))
    ax.set_ylabel(T("Spearman: original × ruidoso", "Spearman: original × noisy"))
    ax.set_title(T("(c) Estabilidade", "(c) Stability"), loc="left")
    ax.legend(frameon=False, fontsize=5.3, loc="lower left")
    y_ig0 = curves[(0, "rho_ig")][-1]
    ax.annotate(T(f"IG oscila mais{NL}nos ECGs sem Chagas", f"IG varies more in{NL}ECGs without Chagas"), xy=(4.9, y_ig0), xytext=(3.3, y_ig0 + 0.028),
                fontsize=6, ha="center", arrowprops=ARW, bbox=BOX)
    ax.set_ylim(min(min(v) for v in curves.values()) - 0.035, 1.003)
    ax.set_xticks([1, 3, 5])
    brax(ax)
    save(fig, "grupos_com_sem_chagas")
    return {lab: dict(F_ig=float(np.mean([r["degradation"]["zero"]["F_ig_signed"] for r in R if r["chagas"] == lab])),
                      F_occ=float(np.mean([r["degradation"]["zero"]["F_occ_signed"] for r in R if r["chagas"] == lab])),
                      rho_gauss5={k: float(curves[(lab, k)][-1]) for k in ("rho_ig", "rho_occ")},
                      share=dict(zip(LEADS, np.round(np.mean(share[lab], 0) * 100, 1).tolist())))
            for lab in (0, 1)}


# =============================================================================== 4. mean degradation / robustness (English only;
# the Portuguese versions come from 04_analyze.py)
def degradation_figure():
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.xai, "*.json")))]
    q = np.array([0, 5, 10, 20, 30])
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.1), sharey=True)
    for ax, ref, ttl in zip(axs, ("zero", "median"), ("Zero baseline", "Median baseline")):
        for key, col, lab in (("ig_signed", C_IG, "IG"), ("occ_signed", C_OCC, "Occlusion")):
            D = np.array([r["degradation"][ref]["D"][key] for r in R])
            m, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(D))
            ax.plot(q, m, "-o", color=col, label=lab, lw=1.5, ms=3)
            ax.fill_between(q, m - 1.96 * se, m + 1.96 * se, color=col, alpha=.15, lw=0)
        ax.plot(q, np.array([r["degradation"][ref]["D_rand_mean"] for r in R]).mean(0), "--s", color=C_RND,
                label="Random (20 perm.)", lw=1, ms=2.5)
        ax.axhline(0, color="k", lw=.5)
        ax.set_xlabel("Masked windows (%)"); ax.set_title(ttl); ax.set_xticks(q)
    axs[0].set_ylabel(r"Drop in $s_c$: $D_m(q)$")
    axs[1].legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.02, 0.42))
    save(fig, "degradation")


def robustness_figure():
    rob = json.load(open(a.summary))["full80"]["robustness"]
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.1), sharey=True)
    for ax, kind, ttl in zip(axs, ("gaussian", "wander"), ("Gaussian noise", "0.3 Hz baseline wander")):
        lv = [0.01, 0.03, 0.05]
        for k, col, lab, dx in (("rho_ig", C_IG, "IG", -.06), ("rho_occ", C_OCC, "Occlusion", .06)):
            e = [rob[f"{kind}/{l}"][k] for l in lv]
            ax.errorbar(np.array(lv) * 100 + dx, [v["est"] for v in e],
                        yerr=[[v["est"] - v["lo"] for v in e], [v["hi"] - v["est"] for v in e]],
                        fmt="-o", color=col, label=lab, capsize=2.5, lw=1.5, ms=3)
        ax.set_title(ttl); ax.set_xlabel("Level (% RMS)"); ax.set_xticks([1, 3, 5])
    axs[0].set_ylabel("Spearman"); axs[0].legend(frameon=False, fontsize=6)
    save(fig, "robustness")


method_schematic()
cases_figure()
stats = groups_figure()
if EN:
    degradation_figure()
    robustness_figure()
print(json.dumps(stats, indent=1))
