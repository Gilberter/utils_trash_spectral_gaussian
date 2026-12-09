#!/usr/bin/env python3
"""
analyze_mcmc_results.py
=======================
Hyper-parameter analysis for the hyperspectral Gaussian-splatting experiments.

Usage
-----
    python analyze_mcmc_results.py --csv mcmc_results.csv --out analysis/
    python analyze_mcmc_results.py --csv mcmc_results.csv --out analysis/ --min-n 5

Produces 10 figures (PNG) + 2 CSV tables in --out:

  01_hyperparameter_effects.png   <- THE ONE TO READ FIRST (forest plot of every knob)
  02_scene_x_family_heatmap.png   which model family wins in which scene
  03_pose_source_check.png        COLMAP / pose-directory effect (catches pose failures)
  04_endmembers_M.png             number of endmembers vs PSNR
  05_opacity_x_scale_reg.png      op-reg x scale-reg interaction
  06_temperature_schedule.png     T schedule effect
  07_metric_agreement.png         does PSNR agree with SSIM / LPIPS / SAM?
  08_per_view_best_vs_median.png  which validation views are hard
  09_variance_explained.png       which knob matters most (adjusted eta^2)
  10_run_timeline.png             chronological runs, running best, pose switches

  hyperparameter_effects.csv      the numbers behind figure 01
  best_configs_per_scene.csv      top-N runs per scene with their key flags

Key idea
--------
Scenes differ by 10+ dB, so raw PSNR cannot be compared across scenes.
Every effect is therefore expressed as  dPSNR = PSNR - mean PSNR of the runs that share the
SAME scene AND the SAME pose source (COLMAP dir).  A value of +1.0 means "1 dB better than
a typical run of that scene with those poses".
"""

import argparse
import os
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------
# Configuration (edit here if your CSV schema or scene lists change)
# ----------------------------------------------------------------------------------------
SYNTHETIC = {
    "ajar",
    "hotdog",
    "cbox_sphere",
    "cbox_dragon",
    "mine_8_balls",
    "dragon",
    "sphere",
}
REAL = {"david", "scene-2", "scene-3", "scene-4", "pinecone"}

COLS = {
    "psnr": "metrics.psnr_mean",
    "ssim": "metrics.ssim_mean",
    "lpips": "metrics.lpips_mean",
    "sam": "metrics.sam_deg_mean",
    "M": "config.Appearance Model.Num Endmembers",
    "DI": "config.Options.DI Model",
    "SG": "config.Options.Specular Global",
    "hint": "config.Options.Set Hint",
    "sh0s": "config.Options.Set Learn SH0 Specular",
    "Ts": "config.Appearance Model.Temperature Start",
    "Te": "config.Appearance Model.Temperature End",
    "areg": "config.Optimisation & Modules Optimization.Abundance Reg",
    "phireg": "config.Optimisation & Modules Optimization.Phi Reg",  # = --psi-reg in the .sh
    "opreg": "config.Regularisation.Opacity Reg",
    "screg": "config.Regularisation.Scale Reg",
    "psiact": "config.Options.PSI Act",
    "init": "config.Appearance Model.Init Mode",
    "colmap": "config.Options.COLMAP Directory",
    "start": "config.Options.Start Time",
}

# hyper-parameters shown in the forest plot, in display order
KNOBS = [
    ("M", "endmembers M"),
    ("family", "model family"),
    ("DI", "DI model"),
    ("hint", "hint"),
    ("sh0s", "learn SH0 specular"),
    ("SG", "specular-global"),
    ("Tsched", "temperature T"),
    ("areg", "a-reg"),
    ("phireg", "psi-reg"),
    ("opreg", "op-reg"),
    ("screg", "scale-reg"),
    ("psiact", "psi activation"),
    ("init", "init mode"),
]

C_SYN, C_REAL = "#2b7bba", "#e07b00"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
    }
)


# ----------------------------------------------------------------------------------------
# Loading / feature engineering
# ----------------------------------------------------------------------------------------
def load(path):
    df = pd.read_csv(path)
    scene_col = "scene" if "scene" in df.columns else "config.Data.Scene Name"
    out = pd.DataFrame({"scene": df[scene_col].astype(str)})
    out["run"] = df["run"] if "run" in df.columns else np.arange(len(df))
    for k, c in COLS.items():
        out[k] = df[c] if c in df.columns else np.nan
    for k in [
        "psnr",
        "ssim",
        "lpips",
        "sam",
        "M",
        "Ts",
        "Te",
        "areg",
        "phireg",
        "opreg",
        "screg",
    ]:
        out[k] = pd.to_numeric(out[k], errors="coerce")
    for k in ["DI", "SG", "hint", "sh0s"]:
        out[k] = out[k].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    out["start"] = pd.to_datetime(out["start"], errors="coerce")
    # per-view columns, kept raw
    view_cols = [c for c in df.columns if re.search(r"per_image\.val_.*\.psnr$", c)]
    for c in view_cols:
        out[c] = df[c]

    out = out[out["psnr"].notna()].copy()
    out["domain"] = np.where(out["scene"].isin(REAL), "real", "synthetic")

    def tag(p):
        parts = str(p).strip("/").split("/")
        if len(parts) < 3:
            return str(p)
        return (
            parts[-3] + "/" + parts[-1]
        )  # e.g. david_colmap3/0   (parent dir + sparse idx)

    out["pose"] = out["colmap"].map(tag)

    def fam(r):
        bits = [
            n
            for n, f in (("DI", r.DI), ("SG", r.SG), ("hint", r.hint), ("SH0s", r.sh0s))
            if f
        ]
        return "+".join(bits) if bits else "diffuse-only"

    out["family"] = out.apply(fam, axis=1)
    out["Tsched"] = out.apply(
        lambda r: f"{r.Ts:g}->{r.Te:g}" if r.Ts != r.Te else f"const {r.Ts:g}", axis=1
    )

    # dPSNR: centred inside (scene, pose) groups; fall back to scene when the group is tiny
    g = out.groupby(["scene", "pose"])["psnr"]
    out["dpsnr"] = out["psnr"] - g.transform("mean")
    out.loc[g.transform("size") < 4, "dpsnr"] = np.nan
    out["dpsnr_scene"] = out["psnr"] - out.groupby("scene")["psnr"].transform("mean")
    return out, view_cols


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:g}"
    return str(v)


# ----------------------------------------------------------------------------------------
# 01  Forest plot of hyper-parameter effects  (the main figure)
# ----------------------------------------------------------------------------------------
def effects_table(df, min_n):
    rows = []
    for dom in ["synthetic", "real"]:
        d = df[(df.domain == dom) & df.dpsnr.notna()]
        for key, label in KNOBS:
            for lv, g in d.groupby(key):
                if len(g) < min_n:
                    continue
                lo, hi = boot_ci(g.dpsnr)
                rows.append(
                    dict(
                        domain=dom,
                        knob=label,
                        key=key,
                        level=fmt(lv),
                        n=len(g),
                        n_scenes=g.scene.nunique(),
                        mean_dpsnr=g.dpsnr.mean(),
                        ci_lo=lo,
                        ci_hi=hi,
                        median_dpsnr=g.dpsnr.median(),
                    )
                )
    return pd.DataFrame(rows)


def plot_forest(df, out, min_n):
    eff = effects_table(df, min_n)
    eff.to_csv(os.path.join(out, "hyperparameter_effects.csv"), index=False)
    if eff.empty:
        return eff
    # y positions: one row per (knob, level) in KNOBS order; both domains drawn on the same row
    order = []
    for key, label in KNOBS:
        lvls = eff[eff.key == key]["level"].unique()
        try:
            lvls = sorted(lvls, key=lambda s: float(s))
        except ValueError:
            lvls = sorted(lvls)
        order += [(key, label, lv) for lv in lvls]
    fig, ax = plt.subplots(figsize=(10.5, 0.36 * len(order) + 2.2))
    ypos = {}
    y, prev = 0, None
    for key, label, lv in order:
        if prev is not None and key != prev:
            y += 0.6
        ypos[(key, lv)] = y
        y += 1
        prev = key
    for i, (key, label) in enumerate(KNOBS):
        ys = [v for (k, _), v in ypos.items() if k == key]
        if ys and i % 2 == 0:
            ax.axhspan(min(ys) - 0.5, max(ys) + 0.5, color="0.94", zorder=0)
    for dom, col, off in (("synthetic", C_SYN, -0.17), ("real", C_REAL, 0.17)):
        e = eff[eff.domain == dom]
        for _, r in e.iterrows():
            yy = ypos[(r.key, r.level)] + off
            sig = (r.ci_lo > 0) or (r.ci_hi < 0)
            ax.plot(
                [r.ci_lo, r.ci_hi],
                [yy, yy],
                color=col,
                lw=2,
                alpha=0.9 if sig else 0.35,
                zorder=2,
            )
            ax.scatter(
                r.mean_dpsnr,
                yy,
                color=col,
                s=34 if sig else 22,
                zorder=3,
                edgecolor="k" if sig else "none",
                linewidth=0.6,
            )
            ax.text(
                ax.get_xlim()[1] if False else r.ci_hi + 0.05,
                yy,
                f"n={int(r.n)}",
                va="center",
                fontsize=6.5,
                color=col,
            )
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([f"{lab}  =  {lv}" for (key, lab, lv) in order])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Δ PSNR (dB) vs. average run of the SAME scene + SAME poses   (right = better)"
    )
    ax.set_title(
        "Which hyper-parameter values help?  (mean effect, 95% bootstrap CI)",
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", alpha=0)
    ax.scatter([], [], color=C_SYN, label="synthetic scenes")
    ax.scatter([], [], color=C_REAL, label="real scenes")
    ax.scatter([], [], color="k", s=34, label="bold + outlined = CI excludes 0")
    ax.legend(loc="lower right", frameon=True)
    fig.text(
        0.01,
        -0.005,
        "Read: a row far right of 0 with a CI that does not touch 0 is a reliable win. Faded rows are within noise.\n"
        "Caveat: knobs are correlated (e.g. DI usually comes with hint+SH0s), so check the model-family rows too.",
        fontsize=7.5,
        va="top",
    )
    save(fig, out, "01_hyperparameter_effects.png")
    return eff


# ----------------------------------------------------------------------------------------
# 02  Scene x family heatmap
# ----------------------------------------------------------------------------------------
def plot_family_heatmap(df, out):
    scenes = [s for s in df.scene.value_counts().index if (df.scene == s).sum() >= 3]
    fams = list(df.family.value_counts().index[:8])
    mean = pd.DataFrame(index=scenes, columns=fams, dtype=float)
    best = mean.copy()
    cnt = mean.copy()
    for s in scenes:
        for f in fams:
            g = df[(df.scene == s) & (df.family == f)]
            if len(g):
                mean.loc[s, f], best.loc[s, f], cnt.loc[s, f] = (
                    g.psnr.mean(),
                    g.psnr.max(),
                    len(g),
                )
    # colour = gap to the best family of that scene (so scenes are comparable)
    gap = mean.sub(mean.max(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(1.2 * len(fams) + 3, 0.5 * len(scenes) + 2))
    im = ax.imshow(
        gap.values.astype(float), cmap="RdYlGn", vmin=-6, vmax=0, aspect="auto"
    )
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_yticks(range(len(scenes)))
    ax.set_yticklabels(scenes)
    for i, s in enumerate(scenes):
        for j, f in enumerate(fams):
            if not np.isnan(mean.loc[s, f]):
                star = "★" if mean.loc[s, f] == mean.loc[s].max() else ""
                ax.text(
                    j,
                    i,
                    f"{star}{mean.loc[s, f]:.1f}\nmax {best.loc[s, f]:.1f} (n={int(cnt.loc[s, f])})",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                )
    ax.grid(False)
    plt.colorbar(im, ax=ax, label="gap to best family of the scene (dB)")
    ax.set_title(
        "Mean PSNR per scene × model family   (★ = best family; colour = gap to it)",
        fontweight="bold",
        loc="left",
    )
    save(fig, out, "02_scene_x_family_heatmap.png")


# ----------------------------------------------------------------------------------------
# 03  Pose-source check
# ----------------------------------------------------------------------------------------
def plot_pose(df, out):
    multi = [s for s in df.scene.unique() if df[df.scene == s].pose.nunique() > 1]
    if not multi:
        multi = list(df.scene.value_counts().index[:4])
    n = len(multi)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.2 * cols, 2.0 * rows + 1.6), squeeze=False
    )
    rng = np.random.default_rng(0)
    for ax, s in zip(axes.ravel(), multi):
        g = df[df.scene == s]
        poses = list(g.groupby("pose").psnr.mean().sort_values().index)
        for i, p in enumerate(poses):
            v = g[g.pose == p].psnr.values
            ax.scatter(
                v,
                i + rng.uniform(-0.15, 0.15, len(v)),
                s=18,
                alpha=0.7,
                color=C_REAL if s in REAL else C_SYN,
            )
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color="k", lw=2)
        ax.set_yticks(range(len(poses)))
        ax.set_yticklabels(
            [p[-34:] + f" (n={(g.pose == p).sum()})" for p in poses], fontsize=7
        )
        ax.set_title(s, fontweight="bold", fontsize=9)
        ax.set_xlabel("PSNR (dB)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(
        "Pose source per scene — if one directory sits ~10 dB below the others, the poses failed, not the hyper-parameters",
        fontweight="bold",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, out, "03_pose_source_check.png")


# ----------------------------------------------------------------------------------------
# 04  Endmembers
# ----------------------------------------------------------------------------------------
def plot_M(df, out, min_n):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, dom, col in zip(axes, ["synthetic", "real"], [C_SYN, C_REAL]):
        d = df[(df.domain == dom) & df.dpsnr.notna()]
        for s, g in d.groupby("scene"):
            m = g.groupby("M").dpsnr.agg(["mean", "count"])
            m = m[m["count"] >= 2]
            if len(m) > 1:
                ax.plot(m.index, m["mean"], "-o", ms=3, lw=1, alpha=0.55, label=s)
        allm = d.groupby("M").dpsnr.agg(["mean", "sem", "count"])
        allm = allm[allm["count"] >= min_n]
        ax.errorbar(
            allm.index,
            allm["mean"],
            yerr=allm["sem"],
            color="k",
            lw=2.5,
            marker="s",
            capsize=3,
            label="all scenes",
        )
        for m_, r in allm.iterrows():
            ax.text(
                m_,
                r["mean"] + (r["sem"] if not np.isnan(r["sem"]) else 0) + 0.1,
                f"n={int(r['count'])}",
                ha="center",
                fontsize=6.5,
            )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{dom} scenes", fontweight="bold")
        ax.set_xlabel("number of endmembers M")
        ax.set_ylabel("Δ PSNR vs. scene+pose mean (dB)")
        ax.legend(fontsize=6.5, ncol=2)
    fig.suptitle(
        "Number of endmembers: thin lines = scenes, thick = pooled (mean ± s.e.m.)",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "04_endmembers_M.png")


# ----------------------------------------------------------------------------------------
# 05  op-reg x scale-reg
# ----------------------------------------------------------------------------------------
def plot_reg(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, dom in zip(axes, ["synthetic", "real"]):
        d = df[df.domain == dom]
        ops = sorted(d.opreg.dropna().unique())
        scs = sorted(d.screg.dropna().unique())
        M = np.full((len(ops), len(scs)), np.nan)
        N = np.zeros_like(M)
        for i, o in enumerate(ops):
            for j, s in enumerate(scs):
                g = d[(d.opreg == o) & (d.screg == s)]
                if len(g):
                    M[i, j] = g.dpsnr_scene.mean()
                    N[i, j] = len(g)
        im = ax.imshow(M, cmap="RdYlGn", vmin=-8, vmax=8, aspect="auto", origin="lower")
        ax.set_xticks(range(len(scs)))
        ax.set_xticklabels([f"{x:g}" for x in scs])
        ax.set_yticks(range(len(ops)))
        ax.set_yticklabels([f"{x:g}" for x in ops])
        for i in range(len(ops)):
            for j in range(len(scs)):
                if N[i, j]:
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:+.1f}\n(n={int(N[i, j])})",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
        ax.set_xlabel("scale-reg")
        ax.set_ylabel("op-reg")
        ax.set_title(dom, fontweight="bold")
        ax.grid(False)
        plt.colorbar(im, ax=ax, label="Δ PSNR vs. scene mean (dB)")
    fig.suptitle(
        "Opacity-reg × scale-reg interaction (empty cell = never tried)",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "05_opacity_x_scale_reg.png")


# ----------------------------------------------------------------------------------------
# 06  Temperature schedule
# ----------------------------------------------------------------------------------------
def plot_T(df, out, min_n):
    d = df[df.dpsnr.notna()]
    counts = d.Tsched.value_counts()
    keep = list(counts[counts >= min_n].index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    rng = np.random.default_rng(0)
    for ax, dom, col in zip(axes, ["synthetic", "real"], [C_SYN, C_REAL]):
        g = d[d.domain == dom]
        ks = [k for k in keep if (g.Tsched == k).sum() >= 2]
        data = [g[g.Tsched == k].dpsnr.values for k in ks]
        if data:
            bp = ax.boxplot(data, showfliers=False, patch_artist=True)
            ax.set_xticks(range(1, len(ks) + 1))
            ax.set_xticklabels(ks)
            for b in bp["boxes"]:
                b.set(facecolor=col, alpha=0.25)
            for i, v in enumerate(data):
                ax.scatter(
                    i + 1 + rng.uniform(-0.12, 0.12, len(v)),
                    v,
                    s=10,
                    color=col,
                    alpha=0.7,
                )
                ax.text(
                    i + 1,
                    ax.get_ylim()[0],
                    f"n={len(v)}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(dom, fontweight="bold")
        ax.set_ylabel("Δ PSNR (dB)")
        ax.set_xlabel("temperature start -> end")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.suptitle("Temperature schedule effect", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "06_temperature_schedule.png")


# ----------------------------------------------------------------------------------------
# 07  Metric agreement
# ----------------------------------------------------------------------------------------
def plot_metrics(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (m, lab) in zip(
        axes, [("ssim", "SSIM"), ("lpips", "LPIPS"), ("sam", "SAM (deg)")]
    ):
        for dom, col in (("synthetic", C_SYN), ("real", C_REAL)):
            g = df[df.domain == dom]
            ax.scatter(g.psnr, g[m], s=12, alpha=0.55, color=col, label=dom)
        rho = df[["psnr", m]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel("PSNR (dB)")
        ax.set_ylabel(lab)
        ax.set_title(f"PSNR vs {lab}   Spearman ρ = {rho:+.2f}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Do the metrics agree? Points far from the trend = runs that win on one metric and lose on another",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "07_metric_agreement.png")


# ----------------------------------------------------------------------------------------
# 08  Per-view best vs median
# ----------------------------------------------------------------------------------------
def plot_views(df, view_cols, out):
    scenes = [s for s in df.scene.value_counts().index if (df.scene == s).sum() >= 5][
        :9
    ]
    n = len(scenes)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(5 * cols, 2.6 * rows + 1), squeeze=False
    )
    for ax, s in zip(axes.ravel(), scenes):
        g = df[df.scene == s]
        vc = [c for c in view_cols if g[c].notna().any()]
        if not vc:
            ax.axis("off")
            continue
        names = [re.search(r"val_(.*)\.png", c).group(1) for c in vc]
        best = g.loc[g.psnr.idxmax()]
        med = g.iloc[(g.psnr - g.psnr.median()).abs().argsort().iloc[0]]
        x = np.arange(len(vc))
        ax.bar(
            x - 0.2,
            [pd.to_numeric(best[c], errors="coerce") for c in vc],
            0.4,
            color="#2a9d4a",
            label=f"best ({best.psnr:.1f})",
        )
        ax.bar(
            x + 0.2,
            [pd.to_numeric(med[c], errors="coerce") for c in vc],
            0.4,
            color="#999",
            label=f"median ({med.psnr:.1f})",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=60, fontsize=6)
        ax.set_title(s, fontweight="bold", fontsize=9)
        ax.set_ylabel("PSNR (dB)")
        ax.legend(fontsize=6.5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(
        "Validation views: best run vs median run (views where both are low = intrinsically hard / badly covered)",
        fontweight="bold",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, out, "08_per_view_best_vs_median.png")


# ----------------------------------------------------------------------------------------
# 09  Variance explained
# ----------------------------------------------------------------------------------------
def adj_eta2(y, g):
    mask = ~(np.isnan(y) | g.isna().values)
    y, g = y[mask], g[mask]
    N = len(y)
    if N < 8:
        return np.nan
    cnt = g.value_counts()
    g = g.where(g.map(cnt) >= 3, "other")
    k = g.nunique()
    if k < 2:
        return 0.0
    tot = ((y - y.mean()) ** 2).sum()
    gm = pd.Series(y).groupby(g.values).transform("mean").values
    between = ((gm - y.mean()) ** 2).sum()
    eta = between / tot if tot > 0 else 0
    return max(0.0, 1 - (1 - eta) * (N - 1) / (N - k))


def plot_importance(df, out):
    keys = [("pose", "pose source (COLMAP dir)")] + KNOBS
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    for ax, dom, col in zip(axes, ["synthetic", "real"], [C_SYN, C_REAL]):
        d = df[df.domain == dom]
        y = d.dpsnr_scene.values
        vals = []
        for key, lab in keys:
            vals.append(
                (
                    lab,
                    adj_eta2(y, d[key].map(fmt).reset_index(drop=True))
                    if len(d)
                    else np.nan,
                )
            )
        vals = sorted(vals, key=lambda t: -(t[1] if not np.isnan(t[1]) else -1))
        ax.barh(
            [v[0] for v in vals][::-1],
            [0 if np.isnan(v[1]) else v[1] for v in vals][::-1],
            color=col,
            alpha=0.85,
        )
        ax.set_title(f"{dom} (n={len(d)} runs)", fontweight="bold")
        ax.set_xlabel("adjusted η²  (share of within-scene PSNR variance explained)")
    fig.suptitle(
        "Which knob matters most? (one knob at a time; correlated knobs share credit)",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "09_variance_explained.png")


# ----------------------------------------------------------------------------------------
# 10  Timeline
# ----------------------------------------------------------------------------------------
def plot_timeline(df, out):
    scenes = [s for s in df.scene.value_counts().index if (df.scene == s).sum() >= 5][
        :9
    ]
    n = len(scenes)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.4 * cols, 2.7 * rows + 1), squeeze=False
    )
    cmap = plt.get_cmap("tab10")
    for ax, s in zip(axes.ravel(), scenes):
        g = df[(df.scene == s) & df.start.notna()].sort_values("start")
        if g.empty:
            ax.axis("off")
            continue
        poses = list(g.pose.unique())
        for i, p in enumerate(poses):
            q = g[g.pose == p]
            ax.scatter(
                q.start, q.psnr, s=16, color=cmap(i % 10), alpha=0.8, label=p[-26:]
            )
        ax.step(g.start, g.psnr.cummax(), where="post", color="k", lw=1.2)
        ax.set_title(f"{s}  (best {g.psnr.max():.2f})", fontweight="bold", fontsize=9)
        ax.set_ylabel("PSNR (dB)")
        ax.legend(fontsize=5.5, loc="lower right")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=6)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(
        "Run history: colour = pose source, black line = running best. A late cluster far below the line = regression (new code/poses)",
        fontweight="bold",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, out, "10_run_timeline.png")


# ----------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------
def best_table(df, out, top=5):
    cols = [
        "scene",
        "run",
        "psnr",
        "ssim",
        "lpips",
        "sam",
        "M",
        "family",
        "Tsched",
        "areg",
        "phireg",
        "opreg",
        "screg",
        "psiact",
        "init",
        "pose",
        "start",
    ]
    rows = [
        g.sort_values("psnr", ascending=False).head(top)[cols]
        for _, g in df.groupby("scene")
    ]
    t = pd.concat(rows)
    t.to_csv(os.path.join(out, "best_configs_per_scene.csv"), index=False)
    print("  wrote best_configs_per_scene.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="mcmc_results.csv")
    ap.add_argument("--out", default="analysis")
    ap.add_argument(
        "--min-n", type=int, default=4, help="min runs per level to show it"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, view_cols = load(a.csv)
    print(
        f"{len(df)} runs with metrics, {df.scene.nunique()} scenes "
        f"({(df.domain == 'synthetic').sum()} synthetic / {(df.domain == 'real').sum()} real)"
    )

    eff = plot_forest(df, a.out, a.min_n)
    plot_family_heatmap(df, a.out)
    plot_pose(df, a.out)
    plot_M(df, a.out, a.min_n)
    plot_reg(df, a.out)
    plot_T(df, a.out, a.min_n)
    plot_metrics(df, a.out)
    plot_views(df, view_cols, a.out)
    plot_importance(df, a.out)
    plot_timeline(df, a.out)
    best_table(df, a.out)

    if eff is not None and not eff.empty:
        sig = eff[(eff.ci_lo > 0) | (eff.ci_hi < 0)].sort_values("mean_dpsnr")
        print("\nReliable effects (95% CI excludes 0):")
        for _, r in sig.iterrows():
            print(
                f"  [{r.domain:9s}] {r.knob:20s} = {r.level:14s} {r.mean_dpsnr:+.2f} dB  (n={int(r.n)}, {int(r.n_scenes)} scenes)"
            )


if __name__ == "__main__":
    main()
