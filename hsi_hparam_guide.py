#!/usr/bin/env python3
"""
Hyperparameter guide for HSI Gaussian Splatting MCMC sweeps.

    python hsi_hparam_guide.py mcmc_results.csv --out hparam_report
    # optional: --synthetic mine_8_balls   or   --real mine_8_balls

Needs: numpy, pandas, matplotlib.

Method (the sweep is not a randomised design, so read this once):
  * Runs are compared only inside the same "protocol" (scene, data folder,
    train/val split, bands, mask). PSNR across protocols is not comparable.
  * score = robust z of PSNR/SAM/SSIM/LPIPS inside a protocol (higher = better).
  * Every scene weighs the same, however many runs it has.
  * "Matched pairs" are runs that differ in exactly one hyperparameter. They are
    the strongest evidence here. Marginal effects can be confounded.
  * Unset (column absent in older runs) and n/a (switch off) match anything.
"""

import argparse
import itertools
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SYNTHETIC = {"ajar", "hotdog", "cbox_sphere", "cbox_dragon"}
REAL = {"david", "scene-2", "scene-3", "scene-4", "pinecone"}
DOMAINS = ["synthetic", "real"]
COLORS = {"synthetic": "#2b6cb0", "real": "#c05621", "unknown": "#718096"}
DI_COLORS = {"True": "#805ad5", "False": "#2f855a"}

M = "Appearance Model.Num Endmembers"
DI = "Options.DI Model"
METRICS = {  # column: (label, sign, minimum scale, weight)
    "metrics.psnr_mean": ("PSNR (dB)", 1, 0.25, 0.40),
    "metrics.sam_deg_mean": ("SAM (deg)", -1, 0.20, 0.30),
    "metrics.ssim_mean": ("SSIM", 1, 0.003, 0.15),
    "metrics.lpips_mean": ("LPIPS", -1, 0.005, 0.15),
}
PSNR, SAM = "metrics.psnr_mean", "metrics.sam_deg_mean"
SPEC_ONLY = [
    "Options.Specular Global",
    "Options.Features Specular",
    "Options.Set Learn SH Specular Global",
    "Options.Set Hint",
    "Options.Set Softplus Specular",
    "Options.Set Softmax Specular",
    "Options.Set Learn SH0 Specular",
    "Options.Set Learn Specular",
    "Options.Spec Act",
    "Options.Hint Init",
    "Regularisation.Hint LR",
    "Regularisation.Hint sparsity reg",
    "Regularisation.Spec Reg",
    "Regularisation.Hint RG",
]
SKIP_PREFIX = ("Data.", "Spectral.", "Logging.")
SKIP_WORDS = ("Directory", "Start Time", "VCA Init Path", "Mask Dir", "Alpha Loss")
WILD = {"unset", "n/a"}


def short(name):
    return name.split(".", 1)[-1]


def canon(v):
    if pd.isna(v):
        return "unset"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"{float(v):g}"
    return str(v)


def order_values(values):
    def key(v):
        try:
            return (0, float(v), "")
        except ValueError:
            return (1, 0.0, v)

    return sorted(values, key=key)


# ---------------------------------------------------------------- data
def load(path, extra_syn, extra_real):
    raw = pd.read_csv(path, low_memory=False)
    syn = (SYNTHETIC | set(extra_syn)) - set(extra_real)
    real = (REAL | set(extra_real)) - set(extra_syn)

    hp = {}
    for col in raw.columns:
        if not col.startswith("config."):
            continue
        name = col[len("config.") :]
        if name.startswith(SKIP_PREFIX) or any(w in name for w in SKIP_WORDS):
            continue
        hp[name] = raw[col].map(canon)
    hp = pd.DataFrame(hp)

    # switches that make other parameters meaningless
    off = hp[DI] == "False"
    for c in hp.columns:
        if c in SPEC_ONLY or c.startswith("Physical Reflection."):
            hp.loc[off, c] = "n/a"
    if "Options.Set Hint" in hp:
        for c in hp.columns:
            if c.startswith("Regularisation.Hint") or c == "Options.Hint Init":
                hp.loc[hp["Options.Set Hint"] == "False", c] = "n/a"
    hp = hp[[c for c in hp.columns if c in (M, DI) or len(set(hp[c]) - WILD) > 1]]

    meta = raw[["run_id", "scene"] + list(METRICS)].copy()
    meta["domain"] = meta.scene.map(
        lambda s: "synthetic" if s in syn else "real" if s in real else "unknown"
    )
    parts = [
        "config.Options.NPY Directory",
        "config.Data.Dataset Train Length",
        "config.Data.Dataset Validation Length",
        "config.Spectral.Num Spectral Bands",
        "config.Data.Mask Flag",
    ]
    meta["protocol"] = meta.scene
    for c in parts:
        meta["protocol"] += "|" + raw[c].map(canon).map(
            lambda s: s.rstrip("/").split("/")[-1]
        )

    valid = meta[PSNR].notna() & (raw["metrics.num_samples"] > 0)
    print(
        f"Loaded {len(raw)} runs, dropped {(~valid).sum()} without validation metrics"
    )
    meta = meta[valid].reset_index(drop=True)
    hp = hp[valid].reset_index(drop=True)

    score = pd.Series(0.0, index=meta.index)
    weight = pd.Series(0.0, index=meta.index)
    for col, (_, sign, floor, w) in METRICS.items():
        g = meta.groupby("protocol")[col]
        iqr = g.transform(lambda x: x.quantile(0.75) - x.quantile(0.25))
        z = (
            sign * (meta[col] - g.transform("median")) / np.maximum(iqr / 1.349, floor)
        ).clip(-3, 3)
        score += w * z.fillna(0)
        weight += w * z.notna()
    meta["score"] = score / weight
    meta["n_protocol"] = meta.groupby("protocol").score.transform("size")
    meta["regret_db"] = meta.groupby("protocol")[PSNR].transform("max") - meta[PSNR]
    main = (
        meta.groupby(["scene", "protocol"])
        .size()
        .sort_values(ascending=False)
        .reset_index()
        .drop_duplicates("scene")
    )
    meta["main"] = meta.protocol.isin(main.protocol)
    return meta, hp


def compare_all(hp):
    """diff[i, j, k] is True when runs i and j really differ in parameter k."""
    vals = hp.to_numpy(dtype=object)
    wild = np.isin(vals.astype(str), list(WILD))
    return (
        (vals[:, None, :] != vals[None, :, :]) & ~wild[:, None, :] & ~wild[None, :, :]
    )


def matched_pairs(meta, hp, diff):
    rows = []
    ndiff = diff.sum(axis=2)
    for _, idx in meta.groupby("protocol").groups.items():
        for i, j in itertools.combinations(idx, 2):
            if ndiff[i, j] != 1:
                continue
            k = int(np.flatnonzero(diff[i, j])[0])
            p = hp.columns[k]
            a, b = order_values([hp.at[i, p], hp.at[j, p]])
            lo, hi = (i, j) if hp.at[i, p] == a else (j, i)
            rows.append(
                dict(
                    param=p,
                    a=a,
                    b=b,
                    scene=meta.at[i, "scene"],
                    domain=meta.at[i, "domain"],
                    d_score=meta.at[hi, "score"] - meta.at[lo, "score"],
                    d_psnr=meta.at[hi, PSNR] - meta.at[lo, PSNR],
                    d_sam=meta.at[hi, SAM] - meta.at[lo, SAM],
                )
            )
    cols = ["param", "a", "b", "scene", "domain", "d_score", "d_psnr", "d_sam"]
    return pd.DataFrame(rows, columns=cols)


def noise_floor(meta, hp):
    key = meta.protocol + "||" + hp.astype(str).agg("|".join, axis=1)
    std = meta.groupby(key)[PSNR].std().dropna()
    return float(max(std.median(), 0.05)) if len(std) else 0.2


def effects(meta, hp):
    """Scene-balanced, shrunk effect of each value, per domain."""
    rows = []
    use = meta.n_protocol >= 3
    for p in hp.columns:
        for (dom, scene), g in meta[use].groupby(["domain", "scene"]):
            t = g.assign(v=hp.loc[g.index, p])
            t = t[~t.v.isin(WILD)]
            if t.v.nunique() < 2:
                continue
            stats = (
                t.groupby(["protocol", "v"]).score.agg(["mean", "size"]).reset_index()
            )
            for _, s in stats.groupby("protocol"):
                if len(s) < 2:
                    continue
                base = s["mean"].mean()
                for r in s.itertuples():
                    shrunk = (r.mean - base) * r.size / (r.size + 3)
                    rows.append((dom, scene, p, r.v, shrunk, r.size))
    e = pd.DataFrame(rows, columns=["domain", "scene", "param", "value", "effect", "n"])
    e = e.groupby(["domain", "scene", "param", "value"], as_index=False).agg(
        effect=("effect", "mean"), n=("n", "sum")
    )
    return e.groupby(["domain", "param", "value"], as_index=False).agg(
        effect=("effect", "mean"), n=("n", "sum"), scenes=("scene", "nunique")
    )


def importance(eff):
    g = eff.groupby(["domain", "param"])
    return g.agg(
        importance=("effect", lambda x: x.max() - x.min()), scenes=("scenes", "max")
    ).reset_index()


def tested_templates(meta, hp, diff, domain, top=5):
    """Real runs used as templates: M is free per scene, everything else fixed."""
    k_m = hp.columns.get_loc(M)
    other = diff.copy()
    other[:, :, k_m] = False
    compatible = other.sum(axis=2) == 0
    pool = meta[(meta.domain == domain) & meta["main"] & (meta.n_protocol >= 3)]
    n_scenes = pool.scene.nunique()
    out, seen = [], set()
    for i in meta.index[meta.domain == domain]:
        match = pool[compatible[i, pool.index]]
        if match.empty or tuple(match.index) in seen:
            continue
        seen.add(tuple(match.index))
        best = match.loc[match.groupby("scene").score.idxmax()]
        out.append(
            dict(
                run=i,
                run_id=meta.at[i, "run_id"],
                coverage=len(best),
                of=n_scenes,
                rank_score=best.score.sum() / (len(best) + 1),
                mean_regret_db=best.regret_db.mean(),
                worst_regret_db=best.regret_db.max(),
                best=best.set_index("scene"),
            )
        )
    out.sort(key=lambda d: (-d["rank_score"], d["mean_regret_db"]))
    return out[:top]


def consensus(meta, hp, eff, pairs, domain):
    """Per-parameter vote. The combination may never have been run together."""
    pool = meta[(meta.domain == domain) & (meta.n_protocol >= 3)]
    good = pool[pool.score >= pool.groupby("scene").score.transform("quantile", 0.75)]
    rows = []
    for p in hp.columns:
        if p == M:
            continue
        e = eff[(eff.domain == domain) & (eff.param == p)]
        mode = hp.loc[good.index, p]
        mode = mode[~mode.isin(WILD)]
        if mode.empty:
            continue
        value, strength = mode.mode().iloc[0], "weak (habit, not tested)"
        if len(e) > 1 and e.effect.max() - e.effect.min() >= 0.15:
            best = e.loc[e.effect.idxmax()]
            value = best.value
            pr = pairs[(pairs.domain == domain) & (pairs.param == p)]
            wins = (
                pr[pr.b == value].d_score.tolist()
                + (-pr[pr.a == value].d_score).tolist()
            )
            if len(wins) >= 3 and np.median(wins) > 0 and best.scenes >= 2:
                strength = "strong (matched pairs, 2+ scenes)"
            elif wins and np.median(wins) > 0:
                strength = "moderate (matched pairs agree)"
            elif wins:
                strength = "conflicting (pairs disagree)"
            else:
                strength = "weak (marginal only)"
        rows.append(dict(parameter=p, value=value, evidence=strength))
    return pd.DataFrame(rows, columns=["parameter", "value", "evidence"])


def scene_verdicts(meta, hp, pairs, noise):
    rows = []
    for scene, g in meta[meta["main"]].groupby("scene"):
        g = g.assign(m=hp.loc[g.index, M].astype(float), di=hp.loc[g.index, DI])
        by_m = g.groupby("m")[PSNR].max()
        pick_m = int(by_m[by_m >= by_m.max() - noise].index.min())
        if len(by_m) < 2:
            m_note = "only one M tested"
        elif pick_m == by_m.index.max():
            m_note = "at upper edge: try larger M"
        elif pick_m == by_m.index.min():
            m_note = "at lower edge: try smaller M"
        else:
            m_note = "interior optimum"

        pr = pairs[(pairs.scene == scene) & (pairs.param == DI)]
        by_di = g.groupby("di")[[PSNR]].max()[PSNR]
        delta, source = np.nan, "untested"
        if len(pr):
            delta, source = pr.d_psnr.median(), f"{len(pr)} matched pairs"
        elif {"True", "False"} <= set(by_di.index):
            delta, source = by_di["True"] - by_di["False"], "best vs best (confounded)"
        if np.isnan(delta):
            verdict = f"UNTESTED (only DI={'/'.join(by_di.index)})"
        elif delta > noise:
            verdict = "LEARN specular"
        elif delta < -noise:
            verdict = "DO NOT learn specular"
        else:
            verdict = "no clear difference"

        best = g.loc[g.score.idxmax()]
        top = g.loc[g[PSNR].idxmax()]
        rows.append(
            dict(
                scene=scene,
                domain=best.domain,
                runs=len(g),
                recommended_M=pick_m,
                M_note=m_note,
                M_tested=",".join(str(int(v)) for v in by_m.index),
                DI_verdict=verdict,
                DI_delta_psnr=delta,
                DI_evidence=source,
                best_run=best.run_id,
                best_M=int(best.m),
                best_DI=best.di,
                best_psnr=best[PSNR],
                best_sam=best[SAM],
                max_psnr_run=top.run_id,
                max_psnr=top[PSNR],
            )
        )
    return pd.DataFrame(rows).sort_values(["domain", "scene"]).reset_index(drop=True)


# ---------------------------------------------------------------- plotting
def save(fig, out, name, title, how):
    wrapped = textwrap.fill("How to read: " + how, int(fig.get_figwidth() * 13))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.01, -0.01, wrapped, fontsize=9, va="top", color="#4a5568")
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def grid(n, ncol=3, w=5.0, h=3.6):
    nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(
        nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False, constrained_layout=True
    )
    for a in ax.flat[n:]:
        a.axis("off")
    return fig, ax.flat


def heat(ax, data, text, cmap, vmin=None, vmax=None):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#edf2f7")
    im = ax.imshow(
        np.ma.masked_invalid(data.to_numpy(float)),
        cmap=cm,
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xticks(range(data.shape[1]), data.columns, rotation=40, ha="right")
    ax.set_yticks(range(data.shape[0]), data.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(
                j,
                i,
                text.iat[i, j],
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(fc="white", alpha=0.65, lw=0, pad=1),
            )
    return im


def table_fig(out, name, title, how, df, widths=None):
    fig, ax = plt.subplots(figsize=(18, 0.42 * len(df) + 1.2))
    ax.axis("off")
    t = ax.table(
        cellText=df.astype(str).values,
        colLabels=df.columns,
        loc="center",
        cellLoc="left",
        colWidths=widths,
    )
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.4)
    for j in range(df.shape[1]):
        t[0, j].set_facecolor("#e2e8f0")
        t[0, j].set_text_props(fontweight="bold")
    save(fig, out, name, title, how)


def plot_guide(out, v):
    df = pd.DataFrame(
        {
            "scene": v.scene,
            "domain": v.domain,
            "use M": v.recommended_M,
            "M status": v.M_note,
            "specular (DI)": v.DI_verdict,
            "ΔPSNR DI on−off": v.DI_delta_psnr.map(
                lambda x: "–" if pd.isna(x) else f"{x:+.2f}"
            ),
            "evidence": v.DI_evidence,
            "best PSNR / SAM": [
                f"{a:.2f} / {b:.2f}" for a, b in zip(v.best_psnr, v.best_sam)
            ],
            "best run": v.best_run.map(lambda s: s.split("/")[-1]),
            "runs": v.runs,
        }
    )
    table_fig(
        out,
        "00_decision_guide",
        "Decision guide: what to set for each scene",
        "Start here. 'use M' is the smallest M within the noise floor of the best PSNR. "
        "UNTESTED means the sweep cannot answer the question: run the missing setting.",
        df,
        [0.09, 0.07, 0.05, 0.16, 0.17, 0.09, 0.13, 0.09, 0.07, 0.04],
    )


def plot_coverage(out, meta, hp):
    t = pd.DataFrame(
        {
            "s": meta.domain.str[:5] + " | " + meta.scene,
            "m": hp[M].astype(float).astype(int),
            "d": hp[DI] == "True",
        }
    )
    n = t.pivot_table(index="s", columns="m", values="d", aggfunc="size")
    on = t.pivot_table(index="s", columns="m", values="d", aggfunc="sum")
    txt = n.copy().astype(object)
    for i, j in itertools.product(range(n.shape[0]), range(n.shape[1])):
        a, b = n.iat[i, j], on.iat[i, j]
        txt.iat[i, j] = "" if pd.isna(a) else f"{int(a)}\n({int(b)} DI)"
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(n) + 2), constrained_layout=True)
    fig.colorbar(heat(ax, n, txt, "Blues"), ax=ax, label="runs")
    ax.set_xlabel("number of endmembers M")
    save(
        fig,
        out,
        "01_coverage",
        "What has actually been tested",
        "Total runs per scene and M, with how many used DI in brackets. Grey cells were never "
        "run, so no other plot can say anything about them.",
    )


def plot_metrics(out, meta):
    order = meta.sort_values(["domain", "scene"]).scene.unique()
    fig, axes = grid(len(METRICS), 2, 7, 4)
    for ax, (col, (label, sign, _, _)) in zip(axes, METRICS.items()):
        for i, s in enumerate(order):
            g = meta[(meta.scene == s) & meta["main"]]
            x = i + np.random.default_rng(i).uniform(-0.2, 0.2, len(g))
            ax.scatter(x, g[col], s=14, alpha=0.6, color=COLORS[g.domain.iat[0]])
        ax.set_xticks(range(len(order)), order, rotation=40, ha="right")
        ax.set_title(f"{label}  ({'higher' if sign > 0 else 'lower'} is better)")
        ax.grid(axis="y", alpha=0.3)
    save(
        fig,
        out,
        "02_metric_spread",
        "How hard each scene is, and how much tuning moves it",
        "Each dot is a run (blue synthetic, orange real, grey unclassified). A tall column means "
        "hyperparameters matter a lot there. Compare heights within a scene, not between scenes.",
    )


def plot_m_curves(out, meta, hp, noise):
    scenes = sorted(meta.scene[meta["main"] & (meta.n_protocol >= 3)].unique())
    for col, num, label in [(PSNR, "03", "PSNR (dB)"), (SAM, "04", "SAM (deg)")]:
        fig, axes = grid(len(scenes))
        for ax, s in zip(axes, scenes):
            g = meta[(meta.scene == s) & meta["main"]]
            g = g.assign(m=hp.loc[g.index, M].astype(float), di=hp.loc[g.index, DI])
            for di, t in g.groupby("di"):
                a = t.groupby("m")[col].agg(["median", "min", "max"])
                best = a["max"] if col == PSNR else a["min"]
                ax.scatter(t.m, t[col], s=10, alpha=0.3, color=DI_COLORS.get(di))
                ax.plot(
                    a.index, best, "o-", color=DI_COLORS.get(di), label=f"best, DI={di}"
                )
                ax.plot(a.index, a["median"], ":", color=DI_COLORS.get(di))
            if col == PSNR:
                ax.axhspan(g[col].max() - noise, g[col].max(), color="gold", alpha=0.25)
                ax.set_ylim(
                    max(g[col].min(), g[col].max() - 6) - 0.3, g[col].max() + 0.5
                )
            ax.set_title(f"{s} ({g.domain.iat[0]})")
            ax.set_xlabel("M")
            ax.set_ylabel(label)
            ax.legend(fontsize=7)
        save(
            fig,
            out,
            f"{num}_endmembers_vs_{label.split()[0].lower()}",
            f"Number of endmembers vs {label}",
            "Solid line is the best run at each M, dotted is the median, dots are runs. Pick the "
            "smallest M where the solid line flattens. The gold PSNR band is within noise of the "
            "best (PSNR view is zoomed to the top 6 dB).",
        )


def plot_di(out, meta, hp, pairs, noise):
    scenes = sorted(meta.scene[meta["main"]].unique())
    fig, axes = grid(2, 2, 7, 0.45 * len(scenes) + 1.5)
    for ax, col, label, fn in [
        (axes[0], PSNR, "best PSNR (dB)", "max"),
        (axes[1], SAM, "best SAM (deg)", "min"),
    ]:
        for i, s in enumerate(scenes):
            g = meta[(meta.scene == s) & meta["main"]]
            best = g.groupby(hp.loc[g.index, DI])[col].agg(fn)
            if len(best) == 2:
                ax.plot(best.values, [i, i], color="#a0aec0", zorder=1)
            for di, val in best.items():
                ax.scatter(val, i, color=DI_COLORS.get(di), s=60, zorder=2)
        ax.set_yticks(range(len(scenes)), scenes)
        ax.set_xlabel(label)
    for di, c in DI_COLORS.items():
        axes[0].scatter([], [], color=c, label=f"DI={di}")
    axes[0].legend()
    save(
        fig,
        out,
        "05_specular_best_vs_best",
        "Learning the specular component: best against best",
        "A long grey line means the choice matters. A single dot means only one setting was "
        "tried. This view is confounded by unequal tuning effort, so confirm it with plot 06.",
    )

    pr = pairs[pairs.param == DI]
    fig, axes = grid(2, 2, 7, 0.45 * len(scenes) + 1.5)
    for ax, col, label in [
        (axes[0], "d_psnr", "ΔPSNR dB (right favours DI)"),
        (axes[1], "d_sam", "ΔSAM deg (left favours DI)"),
    ]:
        for i, s in enumerate(scenes):
            d = pr[pr.scene == s][col]
            if d.empty:
                ax.text(0, i, "no matched pair", fontsize=8, color="gray", ha="center")
                continue
            ax.scatter(d, np.full(len(d), i), alpha=0.5, s=20, color="#805ad5")
            ax.scatter(d.median(), i, marker="D", color="black")
        ax.axvline(0, color="black", lw=0.8)
        if col == "d_psnr":
            ax.axvspan(-noise, noise, color="gray", alpha=0.15)
        ax.set_yticks(range(len(scenes)), scenes)
        ax.set_ylim(-0.7, len(scenes) - 0.3)
        ax.set_xlabel(label)
    save(
        fig,
        out,
        "06_specular_matched_pairs",
        "Specular on minus off, everything else equal",
        "Each dot is a pair of runs that differ only in DI (specular-only settings ignored). The "
        "diamond is the median. Inside the grey band the effect is no bigger than noise.",
    )


def plot_di_m(out, meta, hp):
    scenes = sorted(meta.scene[meta["main"] & (meta.n_protocol >= 3)].unique())
    fig, axes = grid(len(scenes), 3, 5, 2.4)
    for ax, s in zip(axes, scenes):
        g = meta[(meta.scene == s) & meta["main"]]
        t = g.assign(
            m=hp.loc[g.index, M].astype(float).astype(int),
            di="DI=" + hp.loc[g.index, DI],
        )
        p = t.pivot_table(index="di", columns="m", values=PSNR, aggfunc="max")
        txt = p.apply(lambda c: c.map(lambda x: "" if pd.isna(x) else f"{x:.2f}"))
        heat(ax, p, txt, "viridis")
        ax.set_title(s)
    save(
        fig,
        out,
        "07_specular_x_endmembers",
        "Does the best M change when specular is learned?",
        "Best PSNR for each DI and M combination. If the brightest cell moves to a different M "
        "between rows, choose M and DI together.",
    )


def plot_importance(out, imp):
    t = imp[imp.domain.isin(DOMAINS)].pivot(
        index="param", columns="domain", values="importance"
    )
    t = t.loc[t.max(axis=1).sort_values(ascending=False).head(20).index][::-1]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(t) + 1.5), constrained_layout=True)
    y = np.arange(len(t))
    for k, d in enumerate(c for c in DOMAINS if c in t):
        ax.barh(y + 0.4 * k - 0.2, t[d].fillna(0), 0.38, color=COLORS[d], label=d)
    ax.set_yticks(y, [short(p) for p in t.index])
    ax.set_xlabel("score gap between best and worst value")
    ax.legend()
    save(
        fig,
        out,
        "08_importance",
        "Which hyperparameters are worth tuning",
        "Longer bar means a bigger within-scene score gap between values. Tune the top ones and "
        "freeze the rest. A missing bar means the parameter was not varied in that domain.",
    )


def plot_value_effects(out, eff, imp, domain, num):
    e = eff[eff.domain == domain]
    params = imp[imp.domain == domain].nlargest(12, "importance").param.tolist()
    if not params:
        return
    fig, axes = grid(len(params), 3, 5, 3)
    for ax, p in zip(axes, params):
        t = e[e.param == p].set_index("value")
        t = t.loc[order_values(t.index)]
        ax.bar(
            range(len(t)), t.effect, color=np.where(t.effect > 0, "#38a169", "#e53e3e")
        )
        ax.set_xticks(
            range(len(t)),
            [f"{v}\nn={int(r.n)}, {int(r.scenes)} sc" for v, r in t.iterrows()],
            fontsize=7,
        )
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(short(p), fontsize=10)
    save(
        fig,
        out,
        f"{num}_value_effects_{domain}",
        f"Which value to choose: {domain} scenes",
        "Green values do better than the other values tried in the same scene, red do worse. "
        "Trust bars with many runs and 2 or more scenes (sc).",
    )


def plot_pair_effects(out, pairs):
    t = pairs[pairs.domain.isin(DOMAINS)].copy()
    t["change"] = t.param.map(short) + ": " + t.a + " → " + t.b
    keep = t.change.value_counts()
    keep = keep[keep >= 2].head(30).index
    if not len(keep):
        return
    fig, ax = plt.subplots(
        figsize=(11, 0.38 * len(keep) + 1.5), constrained_layout=True
    )
    for i, c in enumerate(keep):
        for off, d in zip((-0.15, 0.15), DOMAINS):
            x = t[(t.change == c) & (t.domain == d)].d_score
            if len(x):
                ax.plot(x.quantile([0.25, 0.75]), [i + off] * 2, color=COLORS[d], lw=2)
                ax.scatter(x.median(), i + off, color=COLORS[d], s=30)
                ax.annotate(str(len(x)), (x.median(), i + off), fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(keep)), keep, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Δscore (right = the new value is better)")
    save(
        fig,
        out,
        "11_one_factor_changes",
        "Controlled evidence: change one thing only",
        "Median and middle 50% of the score change for runs differing in one parameter (blue "
        "synthetic, orange real, number = pairs). This is the most trustworthy hyperparameter plot.",
    )


def plot_agreement(out, eff):
    t = eff[eff.domain.isin(DOMAINS)].pivot_table(
        index=["param", "value"], columns="domain", values="effect"
    )
    if not set(DOMAINS) <= set(t.columns):
        return
    t = t.dropna()
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    ax.scatter(t.synthetic, t.real, color="#4a5568")
    strength = (t.synthetic.abs() + t.real.abs()).nlargest(25).index
    for p, v in strength:
        ax.annotate(
            f"{short(p)}={v}", (t.synthetic[(p, v)], t.real[(p, v)]), fontsize=7
        )
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("effect in synthetic scenes")
    ax.set_ylabel("effect in real scenes")
    save(
        fig,
        out,
        "12_synthetic_vs_real",
        "Do synthetic and real scenes agree?",
        "Top right values are good in both domains and bottom left bad in both. Top left and "
        "bottom right are domain specific: set those separately.",
    )


def plot_templates(out, templates):
    for num, d in zip(("13", "14"), DOMAINS):
        ts = templates[d]
        if not ts:
            continue
        scenes = sorted(set().union(*[set(t["best"].index) for t in ts]))
        reg = pd.DataFrame(
            index=[
                f"#{i + 1} {t['run_id'].split('/')[0].replace('-results', '')}/"
                f"{t['run_id'].split('/')[-1]} ({t['coverage']}/{t['of']})"
                for i, t in enumerate(ts)
            ],
            columns=scenes,
            dtype=float,
        )
        txt = pd.DataFrame("not run", index=reg.index, columns=scenes)
        for i, t in enumerate(ts):
            for s, r in t["best"].iterrows():
                reg.iloc[i, scenes.index(s)] = r.regret_db
                txt.iloc[i, scenes.index(s)] = f"-{r.regret_db:.2f} dB"
        fig, ax = plt.subplots(figsize=(11, 0.7 * len(ts) + 2), constrained_layout=True)
        fig.colorbar(
            heat(ax, reg, txt, "RdYlGn_r", 0, 2), ax=ax, label="PSNR lost (dB)"
        )
        save(
            fig,
            out,
            f"{num}_general_configs_{d}",
            f"Top tested general configurations: {d} (M free per scene)",
            "Each row is one real configuration. Cells show PSNR lost against the best run of "
            "that scene. Prefer green rows with high coverage (brackets). 'not run' is unknown.",
        )


def plot_numeric(out, meta, hp, imp):
    params = []
    for p in imp.groupby("param").importance.max().sort_values(ascending=False).index:
        vals = set(hp[p]) - WILD
        if (
            p != M
            and len(vals) >= 3
            and all(
                x.replace(".", "").replace("-", "").replace("e", "").isdigit()
                for x in vals
            )
        ):
            params.append(p)
    params = params[:9]
    if not params:
        return
    fig, axes = grid(len(params))
    for ax, p in zip(axes, params):
        levels = order_values(set(hp[p]) - WILD)
        for d in DOMAINS:
            g = meta[(meta.domain == d) & ~hp[p].isin(WILD)]
            a = (
                g.groupby([hp.loc[g.index, p], g.scene])
                .score.median()
                .groupby(level=0)
                .mean()
            )
            x = [levels.index(v) for v in order_values(a.index)]
            ax.plot(x, a.loc[order_values(a.index)], "o-", color=COLORS[d], label=d)
        ax.set_xticks(range(len(levels)), levels, fontsize=8)
        ax.set_title(short(p), fontsize=10)
        ax.axhline(0, color="gray", lw=0.6)
        ax.legend(fontsize=7)
    save(
        fig,
        out,
        "15_numeric_responses",
        "Learning rates and weights: where is the sweet spot?",
        "Median score per value, averaged over scenes. Different values may come from different "
        "scenes and settings, so treat shapes as hints and check plot 11.",
    )


def plot_interactions(out, meta, hp, imp):
    top = imp.groupby("param").importance.max().sort_values(ascending=False)
    top = [p for p in top.index if p not in (M,)][:4]
    combos = list(itertools.combinations(top, 2))
    if not combos:
        return
    fig, axes = grid(len(combos), 3, 5, 3.8)
    for ax, (a, b) in zip(axes, combos):
        keep = ~hp[a].isin(WILD) & ~hp[b].isin(WILD)
        t = pd.DataFrame(
            {
                "a": hp[a][keep],
                "b": hp[b][keep],
                "s": meta.score[keep],
                "sc": meta.scene[keep],
            }
        )
        c = (
            t.groupby(["a", "b", "sc"])
            .s.median()
            .groupby(level=[0, 1])
            .mean()
            .unstack()
        )
        if c.empty:
            ax.axis("off")
            continue
        txt = c.apply(lambda col: col.map(lambda x: "" if pd.isna(x) else f"{x:+.2f}"))
        heat(ax, c, txt, "RdYlGn", -1, 1)
        ax.set_ylabel(short(a), fontsize=8)
        ax.set_xlabel(short(b), fontsize=8)
    save(
        fig,
        out,
        "16_interactions",
        "Do the important hyperparameters interact?",
        "Mean score for pairs of values. If the best column changes from row to row, those two "
        "parameters must be tuned together. Grey combinations were never run.",
    )


def plot_pareto(out, meta, hp):
    scenes = sorted(meta.scene[meta["main"] & (meta.n_protocol >= 3)].unique())
    fig, axes = grid(len(scenes))
    for ax, s in zip(axes, scenes):
        g = meta[(meta.scene == s) & meta["main"]].dropna(subset=[SAM])
        for di, t in g.groupby(hp.loc[g.index, DI]):
            ax.scatter(
                t[SAM],
                t[PSNR],
                s=18,
                alpha=0.6,
                color=DI_COLORS.get(di),
                label=f"DI={di}",
            )
        front, best = [], -np.inf
        for i, r in g.sort_values([SAM, PSNR], ascending=[True, False]).iterrows():
            if r[PSNR] > best:
                best = r[PSNR]
                front.append(i)
        ax.plot(g.loc[front, SAM], g.loc[front, PSNR], "k--", lw=1)
        for i in front[-4:]:
            ax.annotate(f"M={hp.at[i, M]}", (g.at[i, SAM], g.at[i, PSNR]), fontsize=7)
        ax.set_title(s)
        ax.set_xlabel("SAM (deg), lower is better")
        ax.set_ylabel("PSNR (dB)")
        ax.legend(fontsize=7)
    save(
        fig,
        out,
        "17_psnr_vs_sam",
        "Image quality against spectral accuracy",
        "The best runs are top left. The dashed Pareto front shows runs where you cannot gain "
        "PSNR without losing spectral accuracy.",
    )


MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def to_period(text, year):
    """'nov', 'november', '11' or '2026-11' -> monthly Period."""
    t = str(text).strip().lower()
    if "-" in t:
        return pd.Period(t, freq="M")
    month = int(t) if t.isdigit() else MONTHS[t[:3]]
    return pd.Period(year=year, month=month, freq="M")


def filter_dates(path, args, out):
    """Filter BEFORE any scoring, so every statistic uses only the selected runs."""
    if not (args.month or args.since or args.after):
        return path
    raw = pd.read_csv(path, low_memory=False)
    when = pd.to_datetime(
        raw["config.Options.Start Time"], errors="coerce"
    ).dt.to_period("M")
    keep = when.notna()
    if args.month:
        keep &= when.isin([to_period(m, args.year) for m in args.month])
    if args.since:  # that month included
        keep &= when >= to_period(args.since, args.year)
    if args.after:  # strictly later months
        keep &= when > to_period(args.after, args.year)
    print("Runs per month:", when.value_counts().sort_index().to_dict())
    print(f"Date filter keeps {keep.sum()} of {len(raw)} runs")
    if not keep.any():
        raise SystemExit("No runs in that period.")
    target = out / "filtered_runs.csv"
    raw[keep].to_csv(target, index=False)
    return target


# ================================================================ parameter sets
OPT = "Optimisation & Modules Optimization."
# (name in your table, CSV column, branch, switch needed for it to act)
PARAMS = [
    ("diffuse_scaler", "Options.Diffuse Scaler", "diffuse", None),
    ("set_global_illumination", "Options.Set Global Illumination", "diffuse", None),
    ("global_illumination_lr", "Options.Global Illumination LR", "diffuse", None),
    ("psi_act", "Options.PSI Act", "diffuse", None),
    # assumed: these two are logged under the "Psi Half-Range" names
    (
        "global_diffuse_scalar_init",
        "Options.Global Diffuse Psi Half-Range Init",
        "diffuse",
        "psi_sigmoid",
    ),
    (
        "global_diffuse_scalar_lr",
        "Options.Global Diffuse Psi Half-Range LR",
        "diffuse",
        "psi_sigmoid",
    ),
    ("set_learn_sh0_psi", "Options.Set Learn SH0 Psi", "diffuse", None),
    ("set_diffuse_psi_scalar", "Options.Set Diffuse Psi Scalar", "diffuse", None),
    ("shN_lr", "Spherical Harmonics.SHN LR", "diffuse", None),
    ("specular_lr", OPT + "Specular LR", "specular", "di"),
    ("set_learn_sh0_specular", "Options.Set Learn SH0 Specular", "specular", "di"),
    ("spec_activation (effective)", "spec_activation", "specular", "di"),
    ("specular_bias", "Options.Specular Bias", "specular", "di"),
    ("specular_global", "Options.Specular Global", "specular", "di"),
    ("features_specular", "Options.Features Specular", "specular", "global"),
    (
        "set_learn_sh_specular_global",
        "Options.Set Learn SH Specular Global",
        "specular",
        "global",
    ),
    ("set_hint", "Options.Set Hint", "specular", "di"),
    ("hint_init", "Options.Hint Init", "specular", "hint"),
    ("hint_lr", "Regularisation.Hint LR", "specular", "hint"),
    ("hint_reg", "Regularisation.Hint sparsity reg", "specular", "hint"),
    ("abundance_lr", OPT + "Abundance LR", "both", None),
    ("endmembers_lr", OPT + "Endmembers LR", "both", None),
    ("means_lr", OPT + "Means LR", "both", None),
    ("scales_lr", OPT + "Scales LR", "both", None),
    ("quats_lr", OPT + "Quats LR", "both", None),
    ("opacities_lr", OPT + "Opacities LR", "both", None),
]


def full_config(path, meta):
    """All config columns, constants included, aligned with meta."""
    raw = (
        pd.read_csv(path, low_memory=False)
        .drop_duplicates("run_id")
        .set_index("run_id")
    )
    raw = raw.loc[meta.run_id]
    cfg = pd.DataFrame(
        {
            c[7:]: raw[c].map(canon).to_numpy()
            for c in raw.columns
            if c.startswith("config.")
        },
        index=meta.index,
    )
    spec = cfg["Options.Spec Act"].copy()
    spec[cfg["Options.Set Softplus Specular"] == "True"] = "softplus"
    spec[cfg["Options.Set Softmax Specular"] == "True"] = "softmax"
    spec[cfg[DI] != "True"] = "n/a"
    cfg["spec_activation"] = spec
    return cfg


def active_masks(cfg):
    di = cfg[DI] == "True"
    return {
        None: pd.Series(True, index=cfg.index),
        "di": di,
        "hint": di & (cfg["Options.Set Hint"] == "True"),
        "global": di & (cfg["Options.Specular Global"] == "True"),
        "psi_sigmoid": cfg["Options.PSI Act"] == "sigmoid",
    }


def values_of(cfg, col, mask):
    """Values of a parameter over the runs where it actually acts."""
    if col not in cfg:
        return pd.Series(dtype=object)
    v = cfg.loc[mask, col]
    return v[~v.isin(WILD)]


# ================================================================ activations
def plot_activations(out, meta, cfg, hp):
    acts = ["sigmoid", "softplus", "softmax"]
    branches = [
        ("Diffuse ψ activation", "Options.PSI Act"),
        ("Specular activation (DI on)", "spec_activation"),
    ]
    hp2 = hp.drop(
        columns=[
            c
            for c in (
                "Options.Spec Act",
                "Options.Set Softplus Specular",
                "Options.Set Softmax Specular",
            )
            if c in hp
        ]
    )
    hp2["spec_activation"] = cfg.spec_activation
    pairs = matched_pairs(meta, hp2, compare_all(hp2))
    scenes = sorted(meta.scene[meta["main"]].unique())

    fig, ax = plt.subplots(5, 2, figsize=(15, 24), constrained_layout=True)
    for j, (title, col) in enumerate(branches):
        use = meta["main"] & cfg[col].isin(acts)
        t = meta[use].assign(act=cfg.loc[use, col])
        grid_of = lambda v, f: t.pivot_table(
            index="scene", columns="act", values=v, aggfunc=f
        ).reindex(index=scenes, columns=acts)
        text = lambda d, fmt: d.apply(
            lambda c: c.map(lambda x: "–" if pd.isna(x) else fmt.format(x))
        )
        count = grid_of("score", "size")
        heat(ax[0, j], count, text(count, "{:.0f}"), "Blues")
        ax[0, j].set_title(f"{title}\nruns tested")
        for row, metric, fn, label, cmap in [
            (1, PSNR, "max", "best PSNR minus best sigmoid (dB)", "RdYlGn"),
            (2, SAM, "min", "best SAM minus best sigmoid (deg)", "RdYlGn_r"),
        ]:
            d = grid_of(metric, fn)
            d = d.sub(d.sigmoid, axis=0)
            heat(ax[row, j], d, text(d, "{:+.2f}"), cmap, -2, 2)
            ax[row, j].set_title(label)
        for k, a in enumerate(acts):
            for off, dom in zip((-0.18, 0.18), DOMAINS):
                x = t[(t.act == a) & (t.domain == dom)].score
                if len(x):
                    box = ax[3, j].boxplot(
                        x, positions=[k + off], widths=0.3, patch_artist=True
                    )
                    box["boxes"][0].set_facecolor(COLORS[dom])
                    ax[3, j].text(
                        k + off, x.max(), f"n={len(x)}", ha="center", fontsize=8
                    )
        ax[3, j].set_xticks(range(3), acts)
        ax[3, j].set_title("score spread (blue synthetic, orange real)")
        pr = pairs[(pairs.param == col) & pairs.a.isin(acts) & pairs.b.isin(acts)]
        ax[4, j].set_title("matched pairs: only the activation differs")
        if pr.empty:
            ax[4, j].text(
                0.5,
                0.5,
                "no matched pairs: not proven",
                ha="center",
                transform=ax[4, j].transAxes,
            )
        else:
            groups = pr.groupby(["a", "b", "scene"]).d_psnr
            for k, (key, x) in enumerate(groups):
                ax[4, j].scatter(x, [k] * len(x), color="#4a5568")
            ax[4, j].set_yticks(
                range(groups.ngroups), [f"{a}→{b} | {s}" for (a, b, s), _ in groups]
            )
            ax[4, j].axvline(0, color="black", lw=0.8)
            ax[4, j].set_xlabel("ΔPSNR (dB)")
    save(
        fig,
        out,
        "20_activations",
        "Sigmoid vs Softplus vs Softmax",
        "Left is diffuse, right is specular. Differences are against sigmoid in the same scene "
        "(green is better). Few runs means weak evidence. Trust the matched pairs most.",
    )


# ================================================================ learning rates
def plot_learning_rates(out, meta, cfg):
    cols = [c for c in cfg.columns if c.endswith(" LR") or c.endswith("LR Final Frac")]
    missing = [n for n, c, _, _ in PARAMS if n.endswith("_lr") and c not in cfg]
    fig, axes = grid(len(cols) + len(missing), 4, 4.2, 3.2)
    branch = {c: b for _, c, b, _ in PARAMS}
    needs = {c: r for _, c, _, r in PARAMS}
    masks = active_masks(cfg)
    rows = []
    for ax, c in zip(axes, cols):
        v = values_of(cfg, c, masks[needs.get(c)])
        levels = order_values(set(v))
        for k, level in enumerate(levels):
            for off, dom in zip((-0.15, 0.15, 0), DOMAINS + ["unknown"]):
                idx = v.index[(v == level) & (meta.loc[v.index, "domain"] == dom)]
                ax.scatter(
                    np.full(len(idx), k + off),
                    meta.loc[idx, "regret_db"],
                    s=10,
                    alpha=0.4,
                    color=COLORS[dom],
                )
        ax.set_xticks(
            range(len(levels)), [f"{x}\nn={(v == x).sum()}" for x in levels], fontsize=8
        )
        ax.invert_yaxis()
        status = (
            ("SWEPT" if len(levels) > 1 else "CONSTANT: never swept")
            if levels
            else "inactive"
        )
        ax.set_title(f"{short(c)} [{branch.get(c, 'other')}]\n{status}", fontsize=9)
        ax.set_ylabel("PSNR lost (dB)", fontsize=8)
        rows.append(
            (short(c), branch.get(c, "other"), ", ".join(levels), len(v), status)
        )
    for ax, name in zip(list(axes)[len(cols) :], missing):
        ax.axis("off")
        ax.text(
            0.5, 0.5, f"{name}\nNOT LOGGED in the CSV", ha="center", color="#c53030"
        )
        rows.append((name, branch_of(name), "–", 0, "not logged"))
    save(
        fig,
        out,
        "21_learning_rates",
        "Every learning rate",
        "Higher on the axis is better. A constant rate has no evidence about whether it is a "
        "good value. Different values may come from different configurations.",
    )
    table_fig(
        out,
        "22_learning_rate_table",
        "Learning rate inventory",
        "CONSTANT rows are candidates for a new sweep, e.g. x0.5, x1 and x2.",
        pd.DataFrame(rows, columns=["parameter", "branch", "values", "runs", "status"]),
    )


def branch_of(name):
    return next(b for n, _, b, _ in PARAMS if n == name)


# ================================================================ per branch
def plot_branches(out, meta, cfg):
    masks = active_masks(cfg)
    for num, branch in [("23", "diffuse"), ("24", "specular"), ("25", "both")]:
        items = [p for p in PARAMS if p[2] == branch]
        fig, axes = grid(len(items), 3, 5, 3.3)
        for ax, (name, col, _, need) in zip(axes, items):
            v = values_of(cfg, col, masks[need] & (meta.n_protocol >= 3))
            levels = order_values(set(v))
            if not levels:
                ax.axis("off")
                reason = "NOT LOGGED" if col not in cfg else "never active"
                ax.text(0.5, 0.5, f"{name}\n{reason}", ha="center", color="#c53030")
                continue
            for off, dom in zip((-0.18, 0.18), DOMAINS):
                for k, level in enumerate(levels):
                    idx = v.index[(v == level) & (meta.loc[v.index, "domain"] == dom)]
                    if len(idx):
                        # one point per scene, so large sweeps do not dominate
                        s = meta.loc[idx].groupby("scene").score.median()
                        ax.scatter(
                            np.full(len(s), k + off),
                            s,
                            s=16,
                            alpha=0.6,
                            color=COLORS[dom],
                        )
                        ax.hlines(
                            s.mean(),
                            k + off - 0.14,
                            k + off + 0.14,
                            color=COLORS[dom],
                            lw=3,
                        )
            ax.set_xticks(
                range(len(levels)),
                [f"{x}\nn={(v == x).sum()}" for x in levels],
                fontsize=8,
            )
            ax.axhline(0, color="gray", lw=0.6)
            ax.set_title(
                name + ("" if len(levels) > 1 else "  (constant)"), fontsize=10
            )
        save(
            fig,
            out,
            f"{num}_branch_{branch}",
            f"{branch.title()} hyperparameters",
            "Only runs where the parameter acts are counted. Each dot is one scene's median "
            "score and the bar is the mean (blue synthetic, orange real). Higher is better.",
        )


# ================================================================ set theory
def plot_sets(out, meta, cfg, hp):
    masks = active_masks(cfg)
    hp2 = hp.assign(spec_activation=cfg.spec_activation).drop(
        columns=[
            "Options.Spec Act",
            "Options.Set Softplus Specular",
            "Options.Set Softmax Specular",
        ],
        errors="ignore",
    )
    pairs = matched_pairs(meta, hp2, compare_all(hp2))
    U = [p[0] for p in PARAMS]
    D = {n for n, _, b, _ in PARAMS if b == "diffuse"}
    S = {n for n, _, b, _ in PARAMS if b == "specular"}
    B = {n for n, _, b, _ in PARAMS if b == "both"}
    L = {n for n, c, _, _ in PARAMS if c in cfg}
    V = {n for n, c, _, r in PARAMS if values_of(cfg, c, masks[r]).nunique() > 1}
    P = {n for n, c, _, _ in PARAMS if c in set(pairs.param)}

    table = pd.DataFrame(
        [[n in x for x in (D, S, B, L, V, P)] for n in U],
        index=U,
        columns=[
            "D diffuse",
            "S specular",
            "B shared",
            "L logged",
            "V varied",
            "P paired",
        ],
    )
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(U) + 2), constrained_layout=True)
    heat(
        ax,
        table.astype(float),
        table.apply(lambda c: c.map({True: "∈", False: "·"})),
        "Greens",
        0,
        1.5,
    )
    save(
        fig,
        out,
        "26_set_membership",
        "Which parameter belongs to which set",
        "V without P means it changed only together with other things (confounded). "
        "L without V was never swept. Not L cannot be analysed at all.",
    )

    report = {
        "D ∪ B (acts on diffuse)": D | B,
        "S ∪ B (acts on specular)": S | B,
        "(D ∪ B) ∩ (S ∪ B) = shared": (D | B) & (S | B),
        "D − S (diffuse only)": D - S,
        "S − D (specular only)": S - D,
        "U − L (not logged)": set(U) - L,
        "L − V (logged, never swept)": L - V,
        "V − P (swept, confounded)": V - P,
        "D ∩ P (diffuse, controlled evidence)": D & P,
        "S ∩ P (specular, controlled evidence)": S & P,
        "B ∩ P (shared, controlled evidence)": B & P,
    }
    lines = ["# Parameter sets", ""]
    for name, members in report.items():
        lines.append(
            f"- **{name}** [{len(members)}]: " + (", ".join(sorted(members)) or "∅")
        )
    (out / "parameter_sets.md").write_text("\n".join(lines), encoding="utf-8")


def plot_run_intersections(out, meta, cfg, top=15):
    """UpSet-style view of which specular/diffuse switches were run together."""
    on = lambda c, v="True": cfg[c] == v
    di = on(DI)
    sets = pd.DataFrame(
        {
            "DI": di,
            "hint": di & on("Options.Set Hint"),
            "global basis": di & on("Options.Specular Global"),
            "SH0 specular": di & on("Options.Set Learn SH0 Specular"),
            "spec softplus": on("spec_activation", "softplus"),
            "spec softmax": on("spec_activation", "softmax"),
            "SH0 psi": on("Options.Set Learn SH0 Psi"),
            "psi softplus": on("Options.PSI Act", "softplus"),
        }
    )
    combos = sets.groupby(list(sets.columns)).groups
    order = sorted(combos.items(), key=lambda kv: -len(kv[1]))[:top]
    fig, (a, b, c) = plt.subplots(
        3,
        1,
        figsize=(13, 11),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1.2, 1.4]},
    )
    for k, (key, idx) in enumerate(order):
        a.bar(k, len(idx), color="#4a5568")
        a.text(k, len(idx), len(idx), ha="center", va="bottom", fontsize=8)
        for off, dom in zip((-0.15, 0.15), DOMAINS):
            s = meta.loc[idx]
            s = s[s.domain == dom].groupby("scene").score.median()
            b.scatter(np.full(len(s), k + off), s, color=COLORS[dom], s=18)
        active = [i for i, flag in enumerate(key) if flag]
        c.scatter([k] * len(key), range(len(key)), color="#e2e8f0", s=60)
        c.plot([k] * len(active), active, "o-", color="black")
    a.set_ylabel("runs")
    b.set_ylabel("score per scene")
    b.axhline(0, color="gray", lw=0.6)
    c.set_yticks(range(sets.shape[1]), sets.columns)
    c.set_xticks([])
    save(
        fig,
        out,
        "27_switch_intersections",
        "Exact intersections of the switches",
        "Each column is one disjoint set of runs: filled dots are the switches on, all others "
        "off. No filled dots means everything is off. Missing columns were rarely or never run.",
    )


def run_addons(path, out, meta, hp):
    cfg = full_config(path, meta)
    plot_activations(out, meta, cfg, hp)
    plot_learning_rates(out, meta, cfg)
    plot_branches(out, meta, cfg)
    plot_sets(out, meta, cfg, hp)
    plot_run_intersections(out, meta, cfg)


def _safe(func):
    """A small date window can leave a plot with no data: skip it and continue."""

    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as err:
            plt.close("all")
            print(f"Skipped {func.__name__}: {type(err).__name__}: {err}")

    return wrapper


for _name in [n for n in list(globals()) if n.startswith("plot_")]:
    globals()[_name] = _safe(globals()[_name])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("csv")
    ap.add_argument("--out", default="hparam_report")
    ap.add_argument("--synthetic", nargs="*", default=[], help="extra synthetic scenes")
    ap.add_argument("--real", nargs="*", default=[], help="extra real scenes")
    ap.add_argument("--month", nargs="+", help="only these months: sep oct nov dec")
    ap.add_argument("--since", help="this month and later, e.g. nov")
    ap.add_argument("--after", help="strictly after this month, e.g. nov")
    ap.add_argument("--year", type=int, default=2026)
    args = ap.parse_args()
    out = Path(f"outputs/{args.out}/")
    out.mkdir(parents=True, exist_ok=True)

    path = filter_dates(args.csv, args, out)
    meta, hp = load(path, args.synthetic, args.real)
    run_addons(path, out, meta, hp)
    diff = compare_all(hp)
    pairs = matched_pairs(meta, hp, diff)
    noise = noise_floor(meta, hp)
    eff = effects(meta, hp)
    imp = importance(eff)
    verdicts = scene_verdicts(meta, hp, pairs, noise)
    templates = {d: tested_templates(meta, hp, diff, d) for d in DOMAINS}

    plot_guide(out, verdicts)
    plot_coverage(out, meta, hp)
    plot_metrics(out, meta)
    plot_m_curves(out, meta, hp, noise)
    plot_di(out, meta, hp, pairs, noise)
    plot_di_m(out, meta, hp)
    plot_importance(out, imp)
    plot_value_effects(out, eff, imp, "synthetic", "09")
    plot_value_effects(out, eff, imp, "real", "10")
    plot_pair_effects(out, pairs)
    plot_agreement(out, eff)
    plot_templates(out, templates)
    plot_numeric(out, meta, hp, imp)
    plot_interactions(out, meta, hp, imp)
    plot_pareto(out, meta, hp)

    # ----- tables and configs
    verdicts.to_csv(out / "per_scene_recommendation.csv", index=False)
    pairs.to_csv(out / "matched_pairs.csv", index=False)
    eff.to_csv(out / "value_effects.csv", index=False)

    scene_cfg = {
        r.scene: {
            "run_id": r.best_run,
            "M": r.best_M,
            "psnr": round(r.best_psnr, 3),
            "config": hp.loc[meta.index[meta.run_id == r.best_run][0]].to_dict(),
        }
        for r in verdicts.itertuples()
    }
    (out / "best_config_per_scene.json").write_text(json.dumps(scene_cfg, indent=2))

    report = [
        "# Hyperparameter report",
        "",
        f"PSNR noise floor from repeated configurations: {noise:.2f} dB.",
        "",
    ]
    general = {}
    for d in DOMAINS:
        cons = consensus(meta, hp, eff, pairs, d)
        cons.to_csv(out / f"consensus_{d}.csv", index=False)
        ts = templates[d]
        general[d] = {
            "tested_top5": [
                {
                    k: t[k]
                    for k in (
                        "run_id",
                        "coverage",
                        "of",
                        "mean_regret_db",
                        "worst_regret_db",
                    )
                }
                | {
                    "M_per_scene": {
                        s: hp.at[meta.index[meta.run_id == r.run_id][0], M]
                        for s, r in t["best"].iterrows()
                    },
                    "config": hp.loc[t["run"]].drop(M).to_dict(),
                }
                for t in ts
            ],
            "consensus_untested_combination": dict(zip(cons.parameter, cons.value)),
        }
        report.append(f"## {d.title()} scenes")
        if ts:
            t = ts[0]
            report.append(
                f"Best tested general config: `{t['run_id']}`, covers "
                f"{t['coverage']}/{t['of']} scenes, mean loss "
                f"{t['mean_regret_db']:.2f} dB, worst {t['worst_regret_db']:.2f} dB."
            )
        report += ["", "| parameter | consensus value | evidence |", "|---|---|---|"]
        report += [
            f"| {r.parameter} | {r.value} | {r.evidence} |" for r in cons.itertuples()
        ]
        report.append("")
        if len(cons):
            table_fig(
                out,
                f"18_recipe_{d}",
                f"Consensus recipe: {d} scenes (M set per scene)",
                "Built one parameter at a time, so run it once before trusting it. Rows "
                "marked weak or conflicting are free to change.",
                cons.assign(parameter=cons.parameter.map(short)),
                [0.35, 0.2, 0.45],
            )
    (out / "general_configs.json").write_text(
        json.dumps(general, indent=2, default=str)
    )

    report += ["## Per scene", ""]
    for r in verdicts.itertuples():
        report.append(
            f"- **{r.scene}** ({r.domain}): M={r.recommended_M} ({r.M_note}; tested "
            f"{r.M_tested}); {r.DI_verdict} [{r.DI_evidence}]; best `{r.best_run}` "
            f"at {r.best_psnr:.2f} dB."
        )
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(
        verdicts[["scene", "domain", "recommended_M", "DI_verdict"]].to_string(
            index=False
        )
    )
    print(f"\nWritten to {out.resolve()}")


if __name__ == "__main__":
    main()
