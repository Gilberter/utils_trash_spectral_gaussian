#!/usr/bin/env python3
"""
analyze_scene.py  -  "what can I still improve in THIS scene?"
===============================================================
Feed it ONE results CSV (one scene) and it studies every config column that actually varied
between your runs (nothing is hard-coded, so new flags are picked up automatically).

    python analyze_scene.py --csv mcmc_results_cbox_sphere.csv --out analysis_sphere/
    python analyze_scene.py --csv mcmc_results_david.csv --out analysis_david/ --top 15

Outputs (in --out)
------------------
  REPORT.md                         <- read this first: findings + suggested next experiments
  01_leaderboard_diff.png           top runs vs. the best run, knob by knob (green = same as best)
  02_marginal_effects.png           every knob level: dB vs. all other runs (95% bootstrap CI)
  03_knob_importance.png            which knob explains the PSNR spread (+ permutation p-value)
  04_paired_single_changes.png      pairs of runs that differ in EXACTLY one knob (cleanest evidence)
  05_one_change_from_best.png       the best run with 1-2 knobs changed: what did it cost?
  06_top_vs_bottom_quartile.png     which levels show up among winners vs. losers
  07_interactions.png               2-knob heatmaps for the 3 most important knobs
  08_per_view.png                   validation views: which ones are hard, best vs. worst runs
  09_metrics_and_overfit.png        PSNR vs SSIM / LPIPS / SAM + train-vs-val gap
  10_timeline_batches.png           chronological runs, launch-date batches, running best
  11_learned_param_diagnostics.png  checkpoint statistics that correlate with PSNR
  knob_levels.csv, paired_changes.csv, runs_clean.csv     the numbers behind the plots

Statistical notes
-----------------
* Runs are NOT independent experiments (a grid with correlated knobs, re-used baselines...).
  Treat p-values as a ranking device, not as proof. The paired single-change plot (04) and the
  repeat-noise estimate in the report are the most trustworthy evidence.
* Knobs that move together in every run (e.g. two flags always set together) are merged into
  one group ("A = B") because their effects cannot be separated.
* The launch date is added as a pseudo-knob ("batch"): if it ranks high, something other than
  hyper-parameters changed between batches (code version, pose files, data) - check that first.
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
GOOD, BAD, NEUTRAL = "#2a9d4a", "#d1495b", "#8a8a8a"

# columns never treated as knobs
EXCLUDE = re.compile(
    r"(Output|Checkpoint|Result|Metrics|Hyperspectral) Directory|Start Time|Seed|Run Number|"
    r"Eval Times|Save Times|Save Steps|Eval Steps|TB Every|CKPT|Debug|Just Test|Detect Anomaly|"
    r"Num Spectral Bands|Start Band|End Band",
    re.IGNORECASE,
)
# config column (friendly name) -> CLI flag, used only to print an approximate command for the best run
CLI = {
    "Num Endmembers": "--n-endmembers",
    "Temperature Start": "--t-start",
    "Temperature End": "--t-end",
    "Abundance Reg": "--a-reg",
    "Phi Reg": "--psi-reg",
    "Opacity Reg": "--op-reg",
    "Scale Reg": "--scale-reg",
    "PSI Act": "--psi-act",
    "Init Mode": "--init-mode",
    "Freeze Reg Until": "--freeze-reg-until",
    "Features Specular": "--features-specular",
    "Hint Init": "--hint-init",
    "Diffuse Scaler": "--diffuse-scaler",
    "Lambda Mask": "--lambda-mask",
    "Hint sparsity reg": "--hint-reg",
    "Max Steps": "--max-steps",
}
CLI_BOOL = {
    "DI Model": "--di-model",
    "Set Hint": "--set-hint",
    "Set Learn SH0 Specular": "--set-learn-sh0-specular",
    "Specular Global": "--specular-global",
    "SAM Loss": "--sam-loss",
    "Mask Loss": "--mask-loss",
}


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
def norm(v):
    if pd.isna(v):
        return "unset"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"{float(v):g}"
    s = str(v).strip()
    if s.lower() in ("true", "false"):
        return s.capitalize()
    try:
        return f"{float(s):g}"
    except ValueError:
        pass
    if "/" in s and len(s) > 20:
        return "/".join(s.strip("/").split("/")[-3:])
    return s


def level_key(s):
    if s == "unset":
        return (0, 0.0, "")
    if s in ("False", "True"):
        return (1, float(s == "True"), "")
    try:
        return (1, float(s), "")
    except ValueError:
        return (2, 0.0, s)


def is_numeric_levels(levels):
    return all(
        level_key(l)[0] == 1 and l not in ("False", "True")
        for l in levels
        if l != "unset"
    )


def friendly(col):
    return col.split(".")[-1]


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def boot_diff(x, rest, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    bx = rng.choice(x, (n, len(x))).mean(1)
    br = rng.choice(rest, (n, len(rest))).mean(1)
    d = bx - br
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


# ----------------------------------------------------------------------------------------
# load + knob discovery
# ----------------------------------------------------------------------------------------
def load(path):
    raw = pd.read_csv(path)
    pcol = next(
        (c for c in ("metrics.psnr_mean", "psnr_mean") if c in raw.columns), None
    )
    if pcol is None:
        raise SystemExit("No PSNR column (metrics.psnr_mean) found in the CSV.")
    n_all = len(raw)
    raw[pcol] = pd.to_numeric(raw[pcol], errors="coerce")
    df = raw[raw[pcol].notna()].copy().reset_index(drop=True)
    df["psnr"] = df[pcol]
    for k, c in (
        ("ssim", "metrics.ssim_mean"),
        ("lpips", "metrics.lpips_mean"),
        ("sam", "metrics.sam_deg_mean"),
    ):
        df[k] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    if "run" not in df.columns:
        df["run"] = [f"row{i}" for i in range(len(df))]
    df["run"] = df["run"].astype(str)
    stc = next(
        (
            c
            for c in ("config.Options.Start Time", "config.Start Time")
            if c in df.columns
        ),
        None,
    )
    df["start"] = pd.to_datetime(df[stc], errors="coerce") if stc else pd.NaT
    scene = None
    for c in ("scene", "config.Data.Scene Name"):
        if c in df.columns and df[c].notna().any():
            scene = str(df[c].dropna().mode().iloc[0])
            break
    return df, raw, n_all, scene or "scene"


def discover_knobs(df, max_levels=12):
    """-> list of dict(name, cols, levels, codes, labels) ; merges columns with identical partitions."""
    cfg = [
        c
        for c in df.columns
        if c.startswith("config.") and c.count(".") >= 2 and not EXCLUDE.search(c)
    ]
    cols = {}
    skipped = []
    for c in cfg:
        lab = df[c].map(norm)
        if lab.nunique() < 2:
            continue
        if lab.nunique() > max_levels:
            skipped.append(c)
            continue
        cols[c] = lab
    if df["start"].notna().sum() >= len(df) * 0.8:
        d = df["start"].dt.strftime("%m-%d")
        if d.nunique() >= 2:
            cols["batch (launch date)"] = d.fillna("unset")
    groups = {}
    for c, lab in cols.items():
        first = {}
        sig = tuple(first.setdefault(v, len(first)) for v in lab)
        groups.setdefault(sig, []).append(c)
    knobs = []
    for sig, cs in groups.items():
        # prefer an informative column as the representative
        cs = sorted(cs, key=lambda c: (c.startswith("batch"), len(c)))
        lab = cols[cs[0]].values
        levels = sorted(set(lab), key=level_key)
        idx = {l: i for i, l in enumerate(levels)}
        names = [friendly(c) for c in cs]
        name = " = ".join(names[:3]) + (" …" if len(names) > 3 else "")
        knobs.append(
            dict(
                name=name,
                cols=cs,
                levels=levels,
                labels=np.array(lab),
                codes=np.array([idx[l] for l in lab]),
            )
        )
    return knobs, skipped


# ----------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------
def eta2(codes, y):
    c = np.bincount(codes)
    s = np.bincount(codes, y)
    tot = ((y - y.mean()) ** 2).sum()
    return (
        0.0
        if tot == 0
        else ((s**2 / np.maximum(c, 1)).sum() - y.sum() ** 2 / len(y)) / tot
    )


def knob_importance(knobs, y, nperm=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    N = len(y)
    for k in knobs:
        kk = len(k["levels"])
        obs = eta2(k["codes"], y)
        perm = np.array([eta2(k["codes"], rng.permutation(y)) for _ in range(nperm)])
        p = (1 + (perm >= obs).sum()) / (1 + nperm)
        adj = max(0.0, 1 - (1 - obs) * (N - 1) / max(N - kk, 1))
        rows.append(dict(knob=k["name"], n_levels=kk, eta2=obs, adj_eta2=adj, p_perm=p))
    return (
        pd.DataFrame(rows)
        .sort_values("adj_eta2", ascending=False)
        .reset_index(drop=True)
    )


def level_table(knobs, y, runs):
    rows = []
    for k in knobs:
        for i, lv in enumerate(k["levels"]):
            m = k["codes"] == i
            x, rest = y[m], y[~m]
            if len(rest) == 0:
                continue
            lo, hi = (
                boot_diff(x, rest)
                if len(x) >= 2 and len(rest) >= 2
                else (np.nan, np.nan)
            )
            rows.append(
                dict(
                    knob=k["name"],
                    level=lv,
                    n=int(m.sum()),
                    mean_psnr=x.mean(),
                    median_psnr=np.median(x),
                    max_psnr=x.max(),
                    std_psnr=x.std(ddof=1) if len(x) > 1 else np.nan,
                    delta_vs_rest=x.mean() - rest.mean(),
                    ci_lo=lo,
                    ci_hi=hi,
                    best_run=runs[m][np.argmax(x)],
                )
            )
    return pd.DataFrame(rows)


def paired_changes(knobs, y, runs):
    C = np.column_stack([k["codes"] for k in knobs])
    N = len(y)
    rows = []
    for i in range(N - 1):
        diff = C[i + 1 :] != C[i]
        one = np.where(diff.sum(1) == 1)[0]
        for o in one:
            j = i + 1 + o
            kk = int(np.where(diff[o])[0][0])
            a, b = C[i, kk], C[j, kk]
            lo_run, hi_run = (i, j) if a < b else (j, i)
            rows.append(
                dict(
                    knob=knobs[kk]["name"],
                    from_level=knobs[kk]["levels"][min(a, b)],
                    to_level=knobs[kk]["levels"][max(a, b)],
                    run_from=runs[lo_run],
                    run_to=runs[hi_run],
                    delta=y[hi_run] - y[lo_run],
                )
            )
    pc = pd.DataFrame(rows)
    return pc


# ----------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------
def plot_leaderboard(df, knobs, imp, out, top):
    order = df.sort_values("psnr", ascending=False)
    rows = list(order.index[:top]) + list(order.index[-3:])
    rows = list(dict.fromkeys(rows))
    best = order.index[0]
    kn = {k["name"]: k for k in knobs}
    cols = [n for n in imp.knob if len(set(kn[n]["labels"][rows])) > 1][:12]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(1.15 * len(cols) + 4.6, 0.36 * len(rows) + 2))
    for r, ri in enumerate(rows):
        for c, n in enumerate(cols):
            same = kn[n]["labels"][ri] == kn[n]["labels"][best]
            ax.add_patch(
                plt.Rectangle(
                    (c, r), 1, 1, color="#cfe8d5" if same else "#f6d3b0", ec="white"
                )
            )
            ax.text(
                c + 0.5,
                r + 0.5,
                kn[n]["labels"][ri],
                ha="center",
                va="center",
                fontsize=7,
            )
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels([c[:22] for c in cols], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels(
        [f"{df.run[i]}   {df.psnr[i]:.2f} dB" for i in rows], fontsize=7.5
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, rotation=35)
    plt.setp(ax.get_xticklabels(), ha="left")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    nt = min(top, len(order))
    if len(rows) > nt:
        ax.axhline(nt, color="k", lw=1.2)
    ax.set_title(
        f"Top {nt} runs and worst 3 vs. the best run ({df.run[best]}).  green = same value as best, orange = different\n"
        "columns sorted by importance; only knobs that vary among the shown runs",
        fontsize=9,
        fontweight="bold",
        loc="left",
        pad=70,
    )
    save(fig, out, "01_leaderboard_diff.png")


def plot_effects(lt, out):
    d = lt[lt.n >= 2].copy()
    if d.empty:
        return
    d["lab"] = d.knob.str[:26] + " = " + d.level
    # keep knob order by max |delta|
    korder = (
        d.groupby("knob")
        .delta_vs_rest.apply(lambda s: s.abs().max())
        .sort_values(ascending=False)
        .index
    )
    d["ko"] = d.knob.map({k: i for i, k in enumerate(korder)})
    d = d.sort_values(
        ["ko", "level"],
        key=lambda s: s if s.name == "ko" else s.map(lambda v: level_key(str(v))),
    )
    d = d.head(60)
    fig, ax = plt.subplots(figsize=(9.5, 0.3 * len(d) + 2))
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows()):
        sig = (r.ci_lo > 0) or (r.ci_hi < 0)
        col = GOOD if r.delta_vs_rest > 0 else BAD
        if not np.isnan(r.ci_lo):
            ax.plot(
                [r.ci_lo, r.ci_hi],
                [yi, yi],
                color=col,
                lw=2,
                alpha=0.9 if sig else 0.35,
            )
        ax.scatter(
            r.delta_vs_rest,
            yi,
            color=col,
            s=36 if r.n >= 3 else 30,
            edgecolor="k" if sig else col,
            facecolor=col if r.n >= 3 else "white",
            linewidth=1,
            zorder=3,
        )
        ax.text(
            max(r.ci_hi if not np.isnan(r.ci_hi) else r.delta_vs_rest, r.delta_vs_rest)
            + 0.05,
            yi,
            f"n={r.n}  best {r.max_psnr:.1f}",
            va="center",
            fontsize=6.5,
            color="0.35",
        )
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d.lab, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Δ PSNR (dB): runs with this value  minus  all other runs     (95% bootstrap CI)"
    )
    ax.set_title(
        "Marginal effect of every knob value  (outlined = CI excludes 0; hollow marker = only 2 runs)",
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", alpha=0)
    save(fig, out, "02_marginal_effects.png")


def plot_importance(imp, out):
    d = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(d) + 1.8))
    cols = [GOOD if p < 0.05 else NEUTRAL for p in d.p_perm]
    ax.barh(d.knob.str[:40], d.adj_eta2, color=cols)
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(
            r.adj_eta2 + 0.005,
            i,
            f"p={r.p_perm:.3f}  ({r.n_levels} levels)",
            va="center",
            fontsize=7,
        )
    ax.set_xlabel(
        "adjusted η²  (fraction of PSNR variance explained by this knob alone)"
    )
    ax.set_title(
        "Which knob matters?  green = permutation p < 0.05",
        fontweight="bold",
        loc="left",
    )
    save(fig, out, "03_knob_importance.png")


def plot_paired(pc, out):
    if pc.empty:
        print("  (no pairs of runs differing in exactly one knob -> skipping 04)")
        return
    g = (
        pc.groupby(["knob", "from_level", "to_level"])
        .delta.agg(["mean", "count", lambda s: (s > 0).mean()])
        .reset_index()
    )
    g.columns = ["knob", "a", "b", "mean", "n", "win"]
    g["lab"] = g.knob.str[:24] + ":  " + g.a + " → " + g.b
    g = (
        g.reindex(g["mean"].abs().sort_values(ascending=False).index)
        .head(28)
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(9.5, 0.33 * len(g) + 2))
    for yi, (_, r) in enumerate(g.iterrows()):
        v = pc[
            (pc.knob == r.knob) & (pc.from_level == r.a) & (pc.to_level == r.b)
        ].delta.values
        ax.scatter(v, np.full(len(v), yi), s=12, color="0.55", alpha=0.6, zorder=2)
        ax.scatter(
            r["mean"],
            yi,
            s=60,
            color=GOOD if r["mean"] > 0 else BAD,
            edgecolor="k",
            zorder=3,
        )
        ax.text(
            ax.get_xlim()[1],
            yi,
            f"  n={int(r.n)}  wins {r.win:.0%}",
            va="center",
            fontsize=6.5,
        )
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g.lab, fontsize=7)
    ax.set_xlabel(
        "Δ PSNR (dB) when ONLY this knob changes   (grey = individual run pairs, big dot = mean)"
    )
    ax.set_title(
        "Controlled comparisons: run pairs that differ in exactly one knob",
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", alpha=0)
    save(fig, out, "04_paired_single_changes.png")


def plot_one_change(df, knobs, out):
    best = df.psnr.idxmax()
    C = np.column_stack([k["codes"] for k in knobs])
    nd = (C != C[best]).sum(1)
    rows = []
    for j in np.where((nd >= 1) & (nd <= 2))[0]:
        ch = [
            f"{knobs[k]['name'][:18]}: {knobs[k]['levels'][C[best, k]]}→{knobs[k]['levels'][C[j, k]]}"
            for k in np.where(C[j] != C[best])[0]
        ]
        rows.append((df.run[j], df.psnr[j] - df.psnr[best], nd[j], "; ".join(ch)))
    if not rows:
        print("  (no run is within 2 knobs of the best -> skipping 05)")
        return
    r = pd.DataFrame(rows, columns=["run", "d", "nd", "chg"]).sort_values("d").head(30)
    fig, ax = plt.subplots(figsize=(10, 0.33 * len(r) + 2))
    ax.barh(
        range(len(r)),
        r.d,
        color=[BAD if v < 0 else GOOD for v in r.d],
        alpha=[1 if n == 1 else 0.55 for n in r.nd][0],
    )
    for i, (_, x) in enumerate(r.iterrows()):
        ax.text(
            0,
            i,
            "  " + x.chg + f"   [{x.run}]",
            va="center",
            ha="left" if x.d < 0 else "right",
            fontsize=6.5,
        )
    ax.axvline(0, color="k")
    ax.set_yticks([])
    ax.set_xlabel(f"Δ PSNR vs best run ({df.run[best]}, {df.psnr[best]:.2f} dB)")
    ax.set_title(
        "Best config with 1–2 knobs changed (what each change cost)",
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", alpha=0)
    save(fig, out, "05_one_change_from_best.png")


def plot_quartiles(knobs, y, out):
    q1, q3 = np.percentile(y, [25, 75])
    top, bot = y >= q3, y <= q1
    rows = []
    for k in knobs:
        for i, lv in enumerate(k["levels"]):
            m = k["codes"] == i
            if m.sum() >= 3:
                rows.append(
                    (
                        k["name"][:24] + " = " + lv,
                        top[m].mean() - bot[m].mean(),
                        int(m.sum()),
                    )
                )
    if not rows:
        return
    r = pd.DataFrame(rows, columns=["lab", "lift", "n"]).sort_values("lift")
    r = pd.concat([r.head(15), r.tail(15)]).drop_duplicates()
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(r) + 2))
    ax.barh(r.lab, r.lift, color=[GOOD if v > 0 else BAD for v in r.lift])
    for i, (_, x) in enumerate(r.iterrows()):
        ax.text(
            x.lift,
            i,
            f" n={x.n}",
            va="center",
            ha="left" if x.lift > 0 else "right",
            fontsize=6.5,
        )
    ax.axvline(0, color="k")
    ax.set_xlabel(
        "share of runs in TOP quartile  −  share in BOTTOM quartile   (levels with ≥3 runs)"
    )
    ax.set_title(
        "Which values show up among winners vs. losers?", fontweight="bold", loc="left"
    )
    ax.tick_params(axis="y", labelsize=7)
    save(fig, out, "06_top_vs_bottom_quartile.png")


def plot_interactions(knobs, imp, y, out):
    kn = {k["name"]: k for k in knobs}
    names = [n for n in imp.knob if 2 <= len(kn[n]["levels"]) <= 8][:3]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    if not pairs:
        return
    fig, axes = plt.subplots(
        1, len(pairs), figsize=(5.2 * len(pairs), 4.4), squeeze=False
    )
    for ax, (a, b) in zip(axes[0], pairs):
        A, B = kn[a], kn[b]
        M = np.full((len(A["levels"]), len(B["levels"])), np.nan)
        N = np.zeros_like(M)
        for i in range(len(A["levels"])):
            for j in range(len(B["levels"])):
                m = (A["codes"] == i) & (B["codes"] == j)
                if m.any():
                    M[i, j], N[i, j] = y[m].mean(), m.sum()
        im = ax.imshow(M, cmap="viridis", origin="lower", aspect="auto")
        ax.set_xticks(range(len(B["levels"])))
        ax.set_xticklabels(B["levels"], rotation=30, fontsize=7)
        ax.set_yticks(range(len(A["levels"])))
        ax.set_yticklabels(A["levels"], fontsize=7)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if N[i, j]:
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:.1f}\nn={int(N[i, j])}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="w" if M[i, j] < np.nanmean(M) else "k",
                    )
        ax.set_xlabel(b[:30])
        ax.set_ylabel(a[:30])
        ax.grid(False)
        plt.colorbar(im, ax=ax, label="mean PSNR")
    fig.suptitle(
        "Interactions of the most important knobs (empty = never run together)",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "07_interactions.png")


def plot_views(df, out):
    vc = [c for c in df.columns if re.search(r"per_image\.val_.*\.psnr$", c)]
    vc = [c for c in vc if df[c].notna().sum() >= 2]
    if not vc:
        return
    names = [re.search(r"val_(.*)\.png", c).group(1) for c in vc]
    V = df[vc].apply(pd.to_numeric, errors="coerce")
    order = df.sort_values("psnr", ascending=False).index
    mid = order[len(order) // 2]
    rows = list(order[:8]) + [mid] + list(order[-4:])
    rows = list(dict.fromkeys(rows))
    vi = np.argsort(
        [int(re.findall(r"\d+", n)[-1]) if re.findall(r"\d+", n) else 0 for n in names]
    )
    fig, (a1, a2) = plt.subplots(
        1,
        2,
        figsize=(12, 0.32 * len(rows) + 3),
        gridspec_kw=dict(width_ratios=[3, 1.2]),
    )
    M = V.loc[rows].values[:, vi]
    im = a1.imshow(M, cmap="RdYlGn", aspect="auto")
    a1.set_xticks(range(len(vi)))
    a1.set_xticklabels([names[i] for i in vi], rotation=40, ha="right", fontsize=7)
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([f"{df.run[r]} {df.psnr[r]:.1f}" for r in rows], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                a1.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.5)
    a1.grid(False)
    plt.colorbar(im, ax=a1, label="PSNR (dB)")
    a1.set_title("top 8 · median · worst 4 runs  × validation view", fontsize=9)
    mm, ss = V.mean().values[vi], V.std().values[vi]
    a2.barh(range(len(vi)), mm, xerr=ss, color="#2b7bba", alpha=0.8)
    a2.set_yticks(range(len(vi)))
    a2.set_yticklabels([names[i] for i in vi], fontsize=7)
    a2.invert_yaxis()
    a2.set_xlabel("mean ± std over all runs (dB)")
    a2.set_title("hard views = low mean", fontsize=9)
    fig.suptitle(
        "Per-view PSNR: views that are low for EVERY run point at data/pose problems, not hyper-parameters",
        fontweight="bold",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, out, "08_per_view.png")


def plot_metrics(df, out):
    tc = [c for c in df.columns if re.search(r"per_image\.train_.*\.psnr$", c)]
    vc = [c for c in df.columns if re.search(r"per_image\.val_.*\.psnr$", c)]
    has_gap = bool(tc) and bool(vc)
    fig, axes = plt.subplots(
        1, 4 if has_gap else 3, figsize=(16 if has_gap else 12.5, 3.9)
    )
    for ax, (m, lab) in zip(
        axes, [("ssim", "SSIM"), ("lpips", "LPIPS"), ("sam", "SAM (deg)")]
    ):
        ok = df[m].notna()
        ax.scatter(df.psnr[ok], df[m][ok], s=18, alpha=0.7)
        b = df.psnr.idxmax()
        ax.scatter(
            df.psnr[b],
            df[m][b],
            s=90,
            facecolor="none",
            edgecolor="k",
            label="best PSNR",
        )
        if ok.sum() > 4:
            rho = df.loc[ok, ["psnr", m]].corr(method="spearman").iloc[0, 1]
            ax.set_title(f"PSNR vs {lab}  ρ={rho:+.2f}", fontsize=9)
        ax.set_xlabel("PSNR (dB)")
        ax.set_ylabel(lab)
        ax.legend(fontsize=7)
    if has_gap:
        trn = df[tc].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        val = df[vc].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        ok = trn.notna() & val.notna()
        if ok.sum() >= 3:
            ax = axes[3]
            ax.scatter(trn[ok], val[ok], s=18)
            lim = [min(trn[ok].min(), val[ok].min()), max(trn[ok].max(), val[ok].max())]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel("train-view PSNR")
            ax.set_ylabel("val-view PSNR")
            ax.set_title("overfitting gap (below line = val worse)", fontsize=9)
        else:
            axes[3].axis("off")
    fig.suptitle(
        "Do the metrics agree?  A run that wins PSNR but loses LPIPS/SAM may be the wrong 'best'",
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save(fig, out, "09_metrics_and_overfit.png")


def plot_timeline(df, out):
    d = df[df.start.notna()].sort_values("start")
    if len(d) < 4:
        return
    day = d.start.dt.strftime("%m-%d")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cm = plt.get_cmap("tab10")
    for i, dd in enumerate(day.unique()):
        m = day == dd
        ax.scatter(
            d.start[m],
            d.psnr[m],
            s=26,
            color=cm(i % 10),
            label=f"launched {dd}  (n={m.sum()}, median {d.psnr[m].median():.1f})",
        )
    ax.step(
        d.start, d.psnr.cummax(), where="post", color="k", lw=1.2, label="running best"
    )
    for _, r in d.nlargest(3, "psnr").iterrows():
        ax.annotate(
            r.run,
            (r.start, r.psnr),
            fontsize=7,
            xytext=(3, 4),
            textcoords="offset points",
        )
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=7)
    ax.set_title(
        "Run history. Batches whose median drops sharply => something besides the hyper-parameters changed "
        "(code, poses, data)",
        fontweight="bold",
        loc="left",
        fontsize=9,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    save(fig, out, "10_timeline_batches.png")


def plot_diag(df, out):
    cand = [
        c
        for c in df.columns
        if re.search(
            r"(endmembers_(min|max)|psi_sh_coeff|specular_.*_(min|max)|Global Diffuse Psi Half-Range|checkpoint_step)",
            c,
        )
    ]
    rows = []
    for c in cand:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() >= 8 and v.nunique() >= 3:
            rows.append(
                (
                    c.replace("metrics.", ""),
                    df.assign(_v=v)[["psnr", "_v"]].corr(method="spearman").iloc[0, 1],
                    int(v.notna().sum()),
                )
            )
    if not rows:
        return
    r = pd.DataFrame(rows, columns=["col", "rho", "n"]).sort_values("rho")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(r) + 1.8))
    ax.barh(r.col, r.rho, color=[GOOD if v > 0 else BAD for v in r.rho])
    ax.axvline(0, color="k")
    ax.set_xlabel("Spearman ρ with PSNR")
    ax.set_title(
        "Learned-parameter statistics vs PSNR (diagnostic, not causal: use to spot collapse / saturation)",
        fontweight="bold",
        loc="left",
        fontsize=9,
    )
    save(fig, out, "11_learned_param_diagnostics.png")


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
def md_table(rows, header):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def write_report(df, raw, n_all, scene, knobs, skipped, imp, lt, pc, out):
    y = df.psnr.values
    runs = df.run.values
    best = df.psnr.idxmax()
    kn = {k["name"]: k for k in knobs}
    L = []
    L.append(f"# Scene analysis: {scene}\n")
    L.append(
        f"* {len(df)} runs with metrics (of {n_all} rows in the CSV).  PSNR: best **{y.max():.2f}** "
        f"({runs[best]}), median {np.median(y):.2f}, worst {y.min():.2f}."
    )
    L.append(
        f"* {len(knobs)} knob groups vary between runs"
        + (f" ({len(skipped)} continuous columns skipped)." if skipped else ".")
    )
    merged = [k for k in knobs if len(k["cols"]) > 1]
    if merged:
        L.append(
            "* Columns that always changed together (effects cannot be separated): "
            + "; ".join(
                "`" + " = ".join(friendly(c) for c in k["cols"]) + "`" for k in merged
            )
        )

    # repeat noise
    C = (
        np.column_stack([k["codes"] for k in knobs])
        if knobs
        else np.zeros((len(df), 0))
    )
    sig = pd.Series([tuple(r) for r in C])
    rep = df.groupby(sig.values).psnr.agg(["count", "std", "min", "max"])
    rep = rep[rep["count"] >= 2]
    L.append("")
    if len(rep):
        L.append(
            f"**Repeat noise:** {len(rep)} identical-config groups; typical spread (std) "
            f"{rep['std'].median():.2f} dB, worst range {(rep['max'] - rep['min']).max():.2f} dB. "
            f"Effects smaller than ~{2 * rep['std'].median():.1f} dB are within noise."
        )
    else:
        L.append(
            "**Repeat noise:** no identical-config repeats exist, so seed noise is unknown. "
            "Re-run the best config 3x before trusting differences below ~1 dB."
        )

    # best config
    L.append("\n## Best run and (approximate) command\n")
    b = df.loc[best]
    flags = []
    for c in df.columns:
        if not c.startswith("config.") or c.count(".") < 2:
            continue
        f = friendly(c)
        v = b[c]
        if f in CLI and not pd.isna(v):
            flags.append(f"{CLI[f]} {norm(v)}")
        elif f in CLI_BOOL and str(v).lower() == "true":
            flags.append(CLI_BOOL[f])
    L.append(
        "```\n"
        + " ".join(flags)
        + "\n```\n_Flag names are inferred from your CSV column names; check them against your launcher._\n"
    )

    # consensus
    top5 = df.sort_values("psnr", ascending=False).head(5).index
    cons, free = [], []
    for k in knobs:
        labs = set(k["labels"][top5])
        (cons if len(labs) == 1 else free).append(
            k["name"]
            + " = "
            + (
                list(labs)[0]
                if len(labs) == 1
                else "/".join(sorted(labs, key=level_key))
            )
        )
    L.append("## What the top-5 runs agree on\n")
    L.append("**Same in all 5:** " + ("; ".join(cons) if cons else "nothing") + "\n")
    L.append(
        "**Differs among them (free to choose):** "
        + ("; ".join(free) if free else "nothing")
        + "\n"
    )

    # importance
    L.append("## Knob ranking\n")
    rows = []
    for _, r in imp.head(10).iterrows():
        k = kn[r.knob]
        sub = lt[(lt.knob == r.knob) & (lt.n >= 2)].sort_values(
            "mean_psnr", ascending=False
        )
        bl = (
            f"{sub.iloc[0].level} ({sub.iloc[0].mean_psnr:.2f}, n={sub.iloc[0].n})"
            if len(sub)
            else "-"
        )
        wl = (
            f"{sub.iloc[-1].level} ({sub.iloc[-1].mean_psnr:.2f}, n={sub.iloc[-1].n})"
            if len(sub)
            else "-"
        )
        rows.append((r.knob, f"{r.adj_eta2:.2f}", f"{r.p_perm:.3f}", bl, wl))
    L.append(
        md_table(
            rows, ["knob", "adj η²", "perm p", "best level (mean PSNR)", "worst level"]
        )
    )

    # paired
    if not pc.empty:
        g = (
            pc.groupby(["knob", "from_level", "to_level"])
            .delta.agg(["mean", "count"])
            .reset_index()
        )
        g = (
            g[g["count"] >= 2]
            .reindex(
                g[g["count"] >= 2]["mean"].abs().sort_values(ascending=False).index
            )
            .head(8)
        )
        if len(g):
            L.append("\n## Controlled single-knob comparisons (≥2 run pairs)\n")
            L.append(
                md_table(
                    [
                        (
                            r.knob,
                            f"{r.from_level} → {r.to_level}",
                            f"{r['mean']:+.2f} dB",
                            int(r["count"]),
                        )
                        for _, r in g.iterrows()
                    ],
                    ["knob", "change", "mean Δ PSNR", "pairs"],
                )
            )

    # recommendations
    L.append("\n## Suggested next experiments\n")
    recs = []
    sig_k = imp[imp.p_perm < 0.05].head(6)
    for _, r in sig_k.iterrows():
        k = kn[r.knob]
        sub = lt[(lt.knob == r.knob) & (lt.n >= 2)].sort_values(
            "mean_psnr", ascending=False
        )
        if len(sub) and sub.iloc[0].level != k["labels"][best]:
            recs.append(
                f"**{r.knob}**: the best run uses `{k['labels'][best]}`, but `{sub.iloc[0].level}` has a higher average "
                f"({sub.iloc[0].mean_psnr:.2f} dB, n={sub.iloc[0].n}). Try the best config with this one change."
            )
    for k in knobs:
        if (
            k["name"].startswith("batch")
            or not is_numeric_levels(k["levels"])
            or len(k["levels"]) < 3
        ):
            continue
        sub = lt[(lt.knob == k["name"]) & (lt.n >= 2)].sort_values(
            "mean_psnr", ascending=False
        )
        if not len(sub):
            continue
        bl = sub.iloc[0].level
        nums = [l for l in k["levels"] if l != "unset"]
        if bl in (nums[0], nums[-1]):
            edge = "lowest" if bl == nums[0] else "highest"
            recs.append(
                f"**{k['name']}**: the best-performing value `{bl}` is the {edge} you tried -> the optimum may lie beyond it; "
                f"extend the range."
            )
    thin = lt[
        (lt.n < 3)
        & (lt.max_psnr >= np.percentile(y, 90))
        & ~lt.knob.str.startswith("batch")
    ]
    for _, r in thin.head(4).iterrows():
        recs.append(
            f"**{r.knob} = {r.level}** reached {r.max_psnr:.2f} dB but only {r.n} run(s) exist: repeat it before drawing conclusions."
        )
    if len(sig_k):
        combo = np.ones(len(df), bool)
        desc = []
        for _, r in sig_k.iterrows():
            sub = lt[(lt.knob == r.knob) & (lt.n >= 2)].sort_values(
                "mean_psnr", ascending=False
            )
            if len(sub):
                combo &= kn[r.knob]["labels"] == sub.iloc[0].level
                desc.append(f"{r.knob}={sub.iloc[0].level}")
        if len(desc) >= 2 and not combo.any():
            recs.append(
                "**Never-tried combination** of the individually best levels: "
                + ", ".join(desc)
            )
    pose = [k for k in knobs if re.search(r"COLMAP|pose", k["name"], re.IGNORECASE)]
    for k in pose:
        sub = lt[lt.knob == k["name"]]
        if sub.mean_psnr.max() - sub.mean_psnr.min() > 3:
            recs.append(
                f"**Pose source ({k['name']})**: levels differ by {sub.mean_psnr.max() - sub.mean_psnr.min():.1f} dB -> "
                f"one pose set is probably broken; use only `{sub.sort_values('mean_psnr').iloc[-1].level}` and re-rank everything else."
            )
    bi = imp[imp.knob.str.startswith("batch")]
    if len(bi) and bi.iloc[0].p_perm < 0.05 and bi.iloc[0].adj_eta2 > 0.15:
        recs.append(
            f"**Batch effect**: launch date explains {bi.iloc[0].adj_eta2:.0%} of PSNR variance. Check what changed between "
            "launches (code version, data/pose files, defaults such as newly added columns) before tuning anything else."
        )
    if len(rep) == 0:
        recs.append(
            "**Measure noise**: repeat the best config 3 times with different seeds."
        )
    L.append(
        "\n".join(f"{i + 1}. {r}" for i, r in enumerate(recs))
        if recs
        else "No clear next step: the data does not isolate a knob."
    )
    L.append(
        "\n\n_p-values come from label-permutation tests over non-independent runs; use them to rank, not to prove._\n"
    )
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(L))
    print("  wrote REPORT.md")


# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Analyse one scene's results CSV")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=12, help="runs shown in the leaderboard")
    a = ap.parse_args()
    df, raw, n_all, scene = load(a.csv)
    out = a.out or f"analysis_{scene}"
    os.makedirs(out, exist_ok=True)
    print(f"{scene}: {len(df)} runs with PSNR (of {n_all} rows)")
    if len(df) < 6:
        raise SystemExit("Need at least 6 runs with metrics for a meaningful analysis.")
    knobs, skipped = discover_knobs(df)
    y, runs = df.psnr.values, df.run.values
    print(f"{len(knobs)} varying knob groups")
    imp = knob_importance(knobs, y)
    lt = level_table(knobs, y, runs)
    pc = paired_changes(knobs, y, runs)
    lt.to_csv(os.path.join(out, "knob_levels.csv"), index=False)
    pc.to_csv(os.path.join(out, "paired_changes.csv"), index=False)
    keep = ["run", "start", "psnr", "ssim", "lpips", "sam"]
    clean = df[keep].copy()
    for k in knobs:
        clean[k["name"]] = k["labels"]
    clean.sort_values("psnr", ascending=False).to_csv(
        os.path.join(out, "runs_clean.csv"), index=False
    )

    plot_leaderboard(df, knobs, imp, out, a.top)
    plot_effects(lt, out)
    plot_importance(imp, out)
    plot_paired(pc, out)
    plot_one_change(df, knobs, out)
    plot_quartiles(knobs, y, out)
    plot_interactions(knobs, imp, y, out)
    plot_views(df, out)
    plot_metrics(df, out)
    plot_timeline(df, out)
    plot_diag(df, out)
    write_report(df, raw, n_all, scene, knobs, skipped, imp, lt, pc, out)


if __name__ == "__main__":
    main()
