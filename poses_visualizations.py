#!/usr/bin/env python3
"""
verify_poses_v2.py - visual + quantitative audit of a COLMAP dataset written by
dust3r_to_colmap_v2.py (train / val / test, one shared PINHOLE camera).

For every image it renders the exported point cloud (z-buffered) from the exported pose and
compares it with the real image/mask. With --gt_dir it also measures pose error vs the
NeRF-synthetic ground truth (Sim(3) fit on TRAIN cameras only, so val/test are held-out) and
renders the cloud again from the GT pose, to tell "wrong pose" apart from "wrong cloud/focal".

PNG outputs (all in --output_dir):
  01_3d_cameras_and_cloud.png        cloud + cameras per split + gaze rays + flagged views
  02_est_vs_gt_cameras_3d.png        (GT) aligned estimated vs GT camera centres, error lines
  03_metric_distributions.png        radius / look-at angle / IoU / colour error
  04_hemisphere_error_map.png        azimuth-elevation map: WHERE on the hemisphere poses fail
  05_error_vs_view_index.png         per-image error vs r_N index (find the bad indices)
  06_localization_confidence.png     v2 'score' vs real GT error (is the score trustworthy?)
  07_overlay_<split>.png             evenly spaced views: GT | render | overlap | blend | GT-pose render
  08_worst_views.png                 worst views by GT rotation error (or by IoU without GT)
  per_view_metrics.csv, verification_summary.json

Example:
  python verify_poses_v2.py --colmap_dir /path/output_dust3r \
      --mask_root /path/hotdog_mask --gt_dir /path/hotdog --output_dir /path/output_dust3r/audit
"""

import argparse
import csv
import json
import os
import re
import struct

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

SPLITS = ("train", "val", "test")
PALETTE = {"train": "#1f77b4", "val": "#2ca02c", "test": "#ff7f0e"}
MARKER = {"train": "o", "val": "^", "test": "s"}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--colmap_dir", required=True, help="has images/ and sparse/0/")
    p.add_argument(
        "--mask_root", default=None, help="GT foreground masks (train/ val/ test/)"
    )
    p.add_argument(
        "--gt_dir", default=None, help="dir with transforms_{train,val,test}.json"
    )
    p.add_argument(
        "--report",
        default=None,
        help="localization_report.json (default: colmap_dir/...)",
    )
    p.add_argument("--output_dir", default=None)
    p.add_argument(
        "--work_res", type=int, default=512, help="long side used for rendering/metrics"
    )
    p.add_argument("--max_points", type=int, default=300_000)
    p.add_argument("--samples_per_split", type=int, default=8)
    p.add_argument("--min_iou", type=float, default=0.80)
    p.add_argument("--max_rot_err_deg", type=float, default=2.0)
    p.add_argument("--max_look_angle_deg", type=float, default=35.0)
    return p.parse_args()


# ------------------------------------------------------------------------------
# COLMAP readers
# ------------------------------------------------------------------------------
def read_cameras_bin(path):
    cams = {}
    counts = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = counts.get(model, 4)
            cams[cid] = {
                "model": model,
                "width": int(w),
                "height": int(h),
                "params": struct.unpack(f"<{k}d", f.read(8 * k)),
            }
    return cams


def read_images_bin(path, split_map=None):  # <-- modified
    ims = []
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", f.read(64))
            name = bytearray()
            while (ch := f.read(1)) != b"\x00":
                name.extend(ch)
            name = name.decode()
            n2 = struct.unpack("<Q", f.read(8))[0]
            pts2d = np.frombuffer(f.read(n2 * 24), dtype=dt).copy()
            R_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            t = np.array([tx, ty, tz])
            c2w = np.eye(4)
            c2w[:3, :3] = R_w2c.T
            c2w[:3, 3] = -R_w2c.T @ t
            ims.append(
                {
                    "id": int(iid),
                    "name": name,
                    "split": (split_map or {}).get(
                        name, name.split("/")[0]
                    ),  # <-- modified
                    "camera_id": int(cid),
                    "R_w2c": R_w2c,
                    "t_w2c": t,
                    "c2w": c2w,
                    "pts2d": pts2d,
                }
            )
    return ims


def read_points3d_bin(path):
    pid, xyz, rgb = [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            p, x, y, z, r, g, b, _e, tl = struct.unpack("<Q3d3BdQ", f.read(51))
            f.seek(tl * 8, os.SEEK_CUR)
            pid.append(p)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(pid), np.array(xyz, np.float64), np.array(rgb, np.uint8)


# ------------------------------------------------------------------------------
# Geometry helpers (same conventions as dust3r_to_colmap_v2.py)
# ------------------------------------------------------------------------------
def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var = (xs**2).sum(1).mean()
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / max(var, 1e-12))
    return s, R, mu_d - s * R @ mu_s


def rot_angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def load_gt(gt_dir):
    poses, fovx = {}, None
    for split in SPLITS:
        p = os.path.join(gt_dir, f"transforms_{split}.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            meta = json.load(f)
        fovx = meta.get("camera_angle_x", fovx)
        for fr in meta["frames"]:
            name = os.path.basename(fr["file_path"])
            if not name.lower().endswith(".png"):
                name += ".png"
            c2w = np.array(fr["transform_matrix"], np.float64)
            c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV
            poses[f"{split}/{name}"] = c2w
    return poses, fovx


def render_cloud(c2w, f_xy, cxy, W, H, xyz, rgb):
    """Z-buffered 2x2 splat. Returns (rgb_img, raw_occupancy, closed_occupancy)."""
    R, c = c2w[:3, :3], c2w[:3, 3]
    cam = (xyz - c) @ R
    z = cam[:, 2]
    ok = z > 1e-3
    cam, z, col = cam[ok], z[ok], rgb[ok]
    u0 = np.rint(f_xy[0] * cam[:, 0] / z + cxy[0]).astype(np.int32)
    v0 = np.rint(f_xy[1] * cam[:, 1] / z + cxy[1]).astype(np.int32)
    order = np.argsort(-z)
    u0, v0, col = u0[order], v0[order], col[order]
    img = np.zeros((H, W, 3), np.uint8)
    occ = np.zeros((H, W), np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            u, v = u0 + du, v0 + dv
            ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            img[v[ins], u[ins]] = col[ins]
            occ[v[ins], u[ins]] = 1
    closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img, occ > 0, closed > 0


def hemisphere_angles(centers, centroid):
    """Azimuth / elevation (deg) of camera centres around the object, using the mean camera
    direction as 'up' (valid for upper-hemisphere captures)."""
    d = centers - centroid
    up = d.mean(0)
    up /= np.linalg.norm(up) + 1e-12
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    ex = np.cross(up, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(up, ex)
    dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    elev = np.degrees(np.arcsin(np.clip(dn @ up, -1, 1)))
    azim = np.degrees(np.arctan2(dn @ ey, dn @ ex))
    return azim, elev


def idx_of(name):
    m = re.findall(r"\d+", os.path.basename(name))
    return int(m[-1]) if m else -1


# ------------------------------------------------------------------------------
# Per-view evaluation
# ------------------------------------------------------------------------------
class Ctx:
    pass


def load_gt_views(im, ctx):
    cam = ctx.cams[im["camera_id"]]
    W, H = cam["width"], cam["height"]
    Ww = ctx.work_res
    Hw = int(round(H * Ww / W))
    path = os.path.join(ctx.images_dir, im["name"])
    gt_rgb = None
    size_ok = True
    if os.path.exists(path):
        with Image.open(path) as p:
            p = p.convert("RGB")
            size_ok = p.size == (W, H)
            gt_rgb = cv2.resize(np.asarray(p), (Ww, Hw), interpolation=cv2.INTER_AREA)
    gt_mask, src = None, "none"
    if ctx.mask_root:
        mp = os.path.join(ctx.mask_root, im["name"])
        if os.path.exists(mp):
            m = np.asarray(Image.open(mp).convert("L"))
            gt_mask = cv2.resize(m, (Ww, Hw), interpolation=cv2.INTER_NEAREST) > 127
            src = "mask"
    if gt_mask is None and gt_rgb is not None:
        border = np.concatenate([gt_rgb[0], gt_rgb[-1], gt_rgb[:, 0], gt_rgb[:, -1]])
        bg = np.median(border, axis=0)
        gt_mask = np.linalg.norm(gt_rgb.astype(np.float32) - bg, axis=-1) > 15
        src = "inferred_bg"
    return gt_rgb, gt_mask, src, size_ok, Ww, Hw


def render_for(im, c2w, ctx, Ww, Hw):
    cam = ctx.cams[im["camera_id"]]
    sx, sy = Ww / cam["width"], Hw / cam["height"]
    fx, fy, cx, cy = cam["params"][:4]
    return render_cloud(
        c2w, (fx * sx, fy * sy), (cx * sx, cy * sy), Ww, Hw, ctx.xyz, ctx.rgb
    )


def metrics_from_render(render, occ_raw, occ, gt_rgb, gt_mask):
    if gt_mask is None:
        return float("nan"), float("nan")
    inter = int((occ & gt_mask).sum())
    union = int((occ | gt_mask).sum())
    iou = inter / max(union, 1)
    both = occ_raw & gt_mask
    if gt_rgb is None or both.sum() < 100:
        col = float("nan")
    else:
        col = float(
            np.abs(
                render[both].astype(np.float32) - gt_rgb[both].astype(np.float32)
            ).mean()
            / 255
        )
    return iou, col


def gt_pose_in_est_frame(gt_c2w, sim3):
    s, R, t = sim3  # gt = s R est + t
    out = np.eye(4)
    out[:3, :3] = R.T @ gt_c2w[:3, :3]
    out[:3, 3] = R.T @ (gt_c2w[:3, 3] - t) / s
    return out


def evaluate_all(ims, ctx):
    recs = []
    for k, im in enumerate(ims):
        gt_rgb, gt_mask, msrc, size_ok, Ww, Hw = load_gt_views(im, ctx)
        r_img, occ_raw, occ = render_for(im, im["c2w"], ctx, Ww, Hw)
        iou, col = metrics_from_render(r_img, occ_raw, occ, gt_rgb, gt_mask)
        c = im["c2w"][:3, 3]
        vec = ctx.centroid - c
        look = float(
            np.degrees(
                np.arccos(
                    np.clip(
                        im["c2w"][:3, 2] @ vec / (np.linalg.norm(vec) + 1e-12), -1, 1
                    )
                )
            )
        )
        rec = {
            "name": im["name"],
            "split": im["split"],
            "idx": idx_of(im["name"]),
            "iou": iou,
            "color_l1": col,
            "radius": float(np.linalg.norm(vec)),
            "look_angle": look,
            "size_ok": size_ok,
            "mask_src": msrc,
            "rot_err": np.nan,
            "trans_err": np.nan,
            "iou_gtpose": np.nan,
            "color_gtpose": np.nan,
            "identity": bool(
                np.allclose(c, 0, atol=1e-6)
                and np.allclose(im["c2w"][:3, :3], np.eye(3), atol=1e-6)
            ),
            "finite": bool(np.isfinite(im["c2w"]).all()),
        }
        if ctx.gt is not None and im["name"] in ctx.gt:
            g = ctx.gt[im["name"]]
            s, R, t = ctx.sim3
            R_al = R @ im["c2w"][:3, :3]
            c_al = s * R @ c + t
            rec["rot_err"] = rot_angle_deg(g[:3, :3], R_al)
            rec["trans_err"] = float(
                np.linalg.norm(g[:3, 3] - c_al) / ctx.gt_radius * 100
            )
            g_est = gt_pose_in_est_frame(g, ctx.sim3)
            gi, goc_raw, goc = render_for(im, g_est, ctx, Ww, Hw)[0:3]
            rec["iou_gtpose"], rec["color_gtpose"] = metrics_from_render(
                gi, goc_raw, goc, gt_rgb, gt_mask
            )
        if im["name"] in ctx.report:
            rep = ctx.report[im["name"]]
            rec["loc_score"] = rep.get("score", np.nan)
            rec["loc_support"] = rep.get("support", np.nan)
            rec["loc_status"] = rep.get("status", "")
        recs.append(rec)
        if (k + 1) % 50 == 0 or k + 1 == len(ims):
            print(f"  evaluated {k + 1}/{len(ims)}")
    return recs


# ------------------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------------------
def plot_3d(ims, ctx, flagged, path):
    fig = plt.figure(figsize=(16, 13), dpi=140)
    views = [
        ("Isometric", 28, -55),
        ("Top-down", 89, -90),
        ("Side (XZ)", 5, -90),
        ("Front (YZ)", 5, 0),
    ]
    sub = np.linspace(0, len(ctx.xyz) - 1, min(6000, len(ctx.xyz)), dtype=int)
    centers = np.array([i["c2w"][:3, 3] for i in ims])
    arrow = max(
        float(np.median(np.linalg.norm(centers - ctx.centroid, axis=1))) * 0.22, 0.05
    )
    for pi, (title, el, az) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, pi, projection="3d")
        ax.scatter(
            *ctx.xyz[sub].T, c=ctx.rgb[sub] / 255.0, s=1.5, alpha=0.65, depthshade=False
        )
        ax.scatter(
            *ctx.centroid, c="magenta", marker="X", s=100, label="centroid", zorder=10
        )
        for s in SPLITS:
            g = [i for i in ims if i["split"] == s]
            if not g:
                continue
            cs = np.array([i["c2w"][:3, 3] for i in g])
            ds = np.array([i["c2w"][:3, 2] for i in g])
            ax.scatter(*cs.T, c=PALETTE[s], marker=MARKER[s], s=22, alpha=0.85, label=s)
            st = max(1, len(g) // 25)
            ax.quiver(
                *cs[::st].T,
                *ds[::st].T,
                length=arrow,
                normalize=True,
                color=PALETTE[s],
                alpha=0.4,
                linewidth=0.8,
            )
        fl = [i for i in ims if i["name"] in flagged]
        if fl:
            ax.scatter(
                *np.array([i["c2w"][:3, 3] for i in fl]).T,
                c="red",
                marker="*",
                s=150,
                edgecolors="black",
                label=f"flagged ({len(fl)})",
                zorder=12,
            )
        ax.set_title(title, fontweight="bold")
        ax.view_init(elev=el, azim=az)
        if pi == 1:
            ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Estimated cameras + exported point cloud", fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)


def plot_est_vs_gt(ims, ctx, recs, path):
    by = {r["name"]: r for r in recs}
    s, R, t = ctx.sim3
    fig = plt.figure(figsize=(15, 7), dpi=140)
    for pi, (title, el, az) in enumerate(
        [("Isometric", 25, -55), ("Top-down", 89, -90)], 1
    ):
        ax = fig.add_subplot(1, 2, pi, projection="3d")
        errs = []
        for im in ims:
            if im["name"] not in ctx.gt:
                continue
            ce = s * R @ im["c2w"][:3, 3] + t
            cg = ctx.gt[im["name"]][:3, 3]
            e = by[im["name"]]["rot_err"]
            errs.append(e)
            ax.plot(
                *zip(ce, cg),
                color=plt.cm.turbo(min(e / 10.0, 1.0)),
                linewidth=1.0,
                alpha=0.9,
            )
            ax.scatter(*cg, c="k", s=6)
            ax.scatter(
                *ce, color=PALETTE[im["split"]], marker=MARKER[im["split"]], s=14
            )
        ax.set_title(
            f"{title}: black = GT, coloured = estimated (aligned)\nline colour = rot. error (red >= 10 deg)"
        )
        ax.view_init(elev=el, azim=az)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_distributions(recs, reproj, args, path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    splits = [s for s in SPLITS if any(r["split"] == s for r in recs)]
    ax = axes[0, 0]
    data = [[r["radius"] for r in recs if r["split"] == s] for s in splits]
    bp = ax.boxplot(data, tick_labels=splits, patch_artist=True, widths=0.45)
    for b, s in zip(bp["boxes"], splits):
        b.set_facecolor(PALETTE[s])
        b.set_alpha(0.6)
    ax.set_title("Camera distance to cloud centroid", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    for ax, key, ttl, rng_ in (
        (axes[0, 1], "look_angle", "Optical-axis angle to centroid (deg)", None),
        (axes[1, 0], "iou", "Silhouette IoU (render vs GT mask)", (0, 1)),
        (axes[1, 1], "color_l1", "Colour L1 (render vs GT, 0-1)", None),
    ):
        for s in splits:
            v = np.array([r[key] for r in recs if r["split"] == s], float)
            v = v[np.isfinite(v)]
            if len(v):
                ax.hist(
                    v,
                    bins=25,
                    range=rng_,
                    alpha=0.55,
                    color=PALETTE[s],
                    label=f"{s} (med={np.median(v):.3f})",
                )
        ax.set_title(ttl, fontweight="bold")
        ax.legend()
        ax.grid(True, ls="--", alpha=0.35)
    axes[1, 0].axvline(args.min_iou, color="red", ls="--")
    if len(reproj):
        axes[1, 1].set_xlabel(
            f"train 2D-3D reproj: mean={reproj.mean():.2f}px med={np.median(reproj):.2f}px"
        )
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_hemisphere_map(recs, ims, ctx, has_gt, path):
    centers = np.array([i["c2w"][:3, 3] for i in ims])
    az, el = hemisphere_angles(centers, ctx.centroid)
    names = [i["name"] for i in ims]
    by = {r["name"]: r for r in recs}
    panels = []
    if has_gt:
        panels.append(
            ("Rotation error vs GT (deg)", [by[n]["rot_err"] for n in names], 0, 10)
        )
    panels.append(("1 - silhouette IoU", [1 - by[n]["iou"] for n in names], 0, 0.5))
    fig = plt.figure(figsize=(8 * len(panels), 7.5), dpi=140)
    for pi, (title, vals, lo, hi) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), pi, projection="polar")
        vals = np.array(vals, float)
        sc = None
        for s in SPLITS:
            m = np.array([by[n]["split"] == s for n in names])
            if m.any():
                sc = ax.scatter(
                    np.radians(az[m]),
                    90 - el[m],
                    c=vals[m],
                    cmap="turbo",
                    vmin=lo,
                    vmax=hi,
                    marker=MARKER[s],
                    s=60,
                    edgecolors="k",
                    linewidths=0.4,
                    label=s,
                )
        for n, a, e, v in zip(names, az, el, vals):
            if np.isfinite(v) and v > lo + 0.2 * (hi - lo):
                ax.annotate(
                    str(by[n]["idx"]),
                    (np.radians(a), 90 - e),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set_rlim(0, 90)
        ax.set_title(
            f"{title}\n(centre = zenith, rim = horizon; labels = r_N of bad views)",
            fontweight="bold",
            fontsize=10,
        )
        ax.legend(loc="lower left", fontsize=8)
        if sc is not None:
            plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.08)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_error_vs_index(recs, has_gt, args, path):
    splits = [s for s in SPLITS if any(r["split"] == s for r in recs)]
    nrows = 3 if has_gt else 2
    fig, axes = plt.subplots(
        nrows,
        len(splits),
        figsize=(6 * len(splits), 3.2 * nrows),
        dpi=130,
        squeeze=False,
    )
    for j, s in enumerate(splits):
        rs = sorted([r for r in recs if r["split"] == s], key=lambda r: r["idx"])
        x = [r["idx"] for r in rs]
        row = 0
        if has_gt:
            e = np.array([r["rot_err"] for r in rs])
            axes[row, j].bar(x, e, color=PALETTE[s])
            axes[row, j].axhline(args.max_rot_err_deg, color="red", ls="--")
            axes[row, j].set_title(
                f"{s}: rotation error vs GT (deg)", fontweight="bold"
            )
            for xi, ei in zip(x, e):
                if ei > max(args.max_rot_err_deg * 2, 5):
                    axes[row, j].annotate(
                        str(xi), (xi, ei), fontsize=7, ha="center", va="bottom"
                    )
            row += 1
        iou = np.array([r["iou"] for r in rs])
        axes[row, j].bar(x, iou, color=PALETTE[s])
        axes[row, j].axhline(args.min_iou, color="red", ls="--")
        axes[row, j].set_ylim(0, 1)
        axes[row, j].set_title(f"{s}: silhouette IoU", fontweight="bold")
        row += 1
        if has_gt:
            axes[row, j].plot(
                x,
                [r["iou_gtpose"] for r in rs],
                ".",
                label="render @ GT pose",
                color="k",
            )
            axes[row, j].plot(
                x, iou, "x", label="render @ estimated pose", color=PALETTE[s]
            )
            axes[row, j].set_ylim(0, 1)
            axes[row, j].legend(fontsize=7)
            axes[row, j].set_title(
                f"{s}: IoU at GT pose vs estimated pose", fontweight="bold"
            )
        else:
            axes[row, j].bar(x, [r["color_l1"] for r in rs], color=PALETTE[s])
            axes[row, j].set_title(f"{s}: colour L1", fontweight="bold")
        axes[-1, j].set_xlabel("image index (r_N)")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loc_confidence(recs, has_gt, args, path):
    rs = [r for r in recs if "loc_score" in r and r["split"] != "train"]
    if not rs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=140)
    if has_gt:
        for s in ("val", "test"):
            g = [r for r in rs if r["split"] == s]
            axes[0].scatter(
                [r["loc_score"] for r in g],
                [r["rot_err"] for r in g],
                c=PALETTE[s],
                label=s,
                s=22,
                alpha=0.8,
            )
        axes[0].axhline(args.max_rot_err_deg, color="red", ls="--")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("v2 localization score (IoU x (1-colour err))")
        axes[0].set_ylabel("true rotation error vs GT (deg, log)")
        axes[0].set_title(
            "Is the score trustworthy? (good = high score <-> low error)",
            fontweight="bold",
        )
        axes[0].legend()
        axes[0].grid(True, ls="--", alpha=0.35)
    else:
        axes[0].scatter([r["loc_score"] for r in rs], [r["iou"] for r in rs], s=20)
        axes[0].set_xlabel("v2 score")
        axes[0].set_ylabel("audit IoU")
    sup = np.array([r["loc_support"] for r in rs], float)
    axes[1].hist(
        sup[np.isfinite(sup)], bins=range(int(np.nanmax(sup)) + 3), color="gray"
    )
    axes[1].set_title(
        "Hypotheses agreeing with the chosen pose (support)", fontweight="bold"
    )
    axes[1].set_xlabel("support count")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def render_grid(chosen, ims_by_name, ctx, has_gt, title, path):
    if not chosen:
        return
    ncol = 5 if has_gt else 4
    fig, axes = plt.subplots(
        len(chosen),
        ncol,
        figsize=(3.3 * ncol, 3.3 * len(chosen)),
        dpi=110,
        squeeze=False,
    )
    for i, rec in enumerate(chosen):
        im = ims_by_name[rec["name"]]
        gt_rgb, gt_mask, _, _, Ww, Hw = load_gt_views(im, ctx)
        r_img, occ_raw, occ = render_for(im, im["c2w"], ctx, Ww, Hw)
        a = axes[i]
        a[0].imshow(gt_rgb)
        a[0].set_title(f"{rec['name']}\nGT image", fontsize=8, fontweight="bold")
        a[1].imshow(r_img)
        a[1].set_title(
            f"render @ estimated pose\ncolourL1={rec['color_l1']:.3f}", fontsize=8
        )
        comp = np.zeros((Hw, Ww, 3), np.uint8)
        if gt_mask is not None:
            comp[occ & gt_mask] = (40, 210, 70)
            comp[~occ & gt_mask] = (230, 50, 50)
            comp[occ & ~gt_mask] = (50, 120, 240)
        a[2].imshow(comp)
        t2 = f"IoU={rec['iou']:.3f}"
        if has_gt:
            t2 += f" | rot err={rec['rot_err']:.1f} deg"
        a[2].set_title(t2 + "\ngreen=match red=missed blue=spill", fontsize=8)
        blend = (0.5 * gt_rgb + 0.5 * np.where(occ_raw[..., None], r_img, 0)).astype(
            np.uint8
        )
        a[3].imshow(blend)
        a[3].set_title("50% GT + 50% render\n(ghosting = pose error)", fontsize=8)
        if has_gt:
            g_est = gt_pose_in_est_frame(ctx.gt[rec["name"]], ctx.sim3)
            gi = render_for(im, g_est, ctx, Ww, Hw)[0]
            a[4].imshow(gi)
            a[4].set_title(f"render @ GT pose\nIoU={rec['iou_gtpose']:.3f}", fontsize=8)
        for x in a:
            x.axis("off")
    fig.suptitle(title, fontweight="bold", y=1.0)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------
def main():
    args = parse_args()
    colmap_dir = os.path.abspath(args.colmap_dir)
    out = os.path.abspath(args.output_dir or os.path.join(colmap_dir, "audit"))
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(colmap_dir, "sparse", "0")

    print("[Audit] reading COLMAP ...")
    cams = read_cameras_bin(os.path.join(sp, "cameras.bin"))
    _si = os.path.join(colmap_dir, "split_info.json")
    _split_map = json.load(open(_si)).get("splits") if os.path.exists(_si) else None
    ims = read_images_bin(os.path.join(sp, "images.bin"), _split_map)
    pid, xyz, rgb = read_points3d_bin(os.path.join(sp, "points3D.bin"))
    if len(ims) == 0 or len(xyz) == 0:
        raise SystemExit("empty reconstruction")
    if len(xyz) > args.max_points:
        keep = np.linspace(0, len(xyz) - 1, args.max_points, dtype=int)
        xyz_r, rgb_r = xyz[keep], rgb[keep]
    else:
        xyz_r, rgb_r = xyz, rgb

    ctx = Ctx()
    ctx.cams, ctx.images_dir, ctx.mask_root = (
        cams,
        os.path.join(colmap_dir, "images"),
        args.mask_root,
    )
    ctx.xyz, ctx.rgb, ctx.work_res = xyz_r, rgb_r, args.work_res
    ctx.centroid = np.median(xyz, axis=0)
    ctx.gt, ctx.sim3, ctx.gt_radius = None, None, 1.0
    rep_path = args.report or os.path.join(colmap_dir, "localization_report.json")
    ctx.report = json.load(open(rep_path)) if os.path.exists(rep_path) else {}

    has_gt = False
    if args.gt_dir:
        gt, fovx = load_gt(args.gt_dir)
        tr = [i for i in ims if i["split"] == "train" and i["name"] in gt]
        if len(tr) >= 4:
            ctx.gt = gt
            ctx.sim3 = umeyama(
                np.array([i["c2w"][:3, 3] for i in tr]),
                np.array([gt[i["name"]][:3, 3] for i in tr]),
            )
            ctx.gt_radius = float(
                np.mean(np.linalg.norm([gt[i["name"]][:3, 3] for i in tr], axis=1))
            )
            has_gt = True
            cam0 = next(iter(cams.values()))
            if fovx:
                f_gt = 0.5 * cam0["width"] / np.tan(0.5 * fovx)
                print(
                    f"[GT] focal: exported {cam0['params'][0]:.1f}px vs GT {f_gt:.1f}px "
                    f"({(cam0['params'][0] / f_gt - 1) * 100:+.1f}%) | Sim3 scale={ctx.sim3[0]:.4f}"
                )
        else:
            print("[GT] fewer than 4 matching train views; GT evaluation skipped")

    # intrinsics + track reprojection audit
    bad_cams = {
        "non_pinhole": sum(c["model"] != 1 for c in cams.values()),
        "aspect_stretched": sum(
            not np.isclose(c["params"][0], c["params"][1], rtol=1e-3)
            for c in cams.values()
        ),
        "off_center_pp": sum(
            not (
                np.isclose(c["params"][2], c["width"] / 2, atol=1.5)
                and np.isclose(c["params"][3], c["height"] / 2, atol=1.5)
            )
            for c in cams.values()
        ),
    }
    reproj, neg_depth = [], 0
    for im in ims:
        p2 = im["pts2d"]
        v = p2["pid"] > 0 if len(p2) else np.zeros(0, bool)
        if not v.any():
            continue
        cam = cams[im["camera_id"]]
        fx, fy, cx, cy = cam["params"][:4]
        w = xyz[np.searchsorted(pid, p2["pid"][v])]
        c = w @ im["R_w2c"].T + im["t_w2c"]
        neg_depth += int((c[:, 2] <= 0).sum())
        pu = fx * c[:, 0] / np.maximum(c[:, 2], 1e-8) + cx
        pv = fy * c[:, 1] / np.maximum(c[:, 2], 1e-8) + cy
        reproj.append(np.hypot(p2["x"][v] - pu, p2["y"][v] - pv))
    reproj = np.concatenate(reproj) if reproj else np.empty(0)

    print("[Audit] rendering + scoring every view ...")
    recs = evaluate_all(ims, ctx)
    ims_by_name = {i["name"]: i for i in ims}

    # duplicate centres
    cen = np.array([i["c2w"][:3, 3] for i in ims])
    dm = np.linalg.norm(cen[:, None] - cen[None], axis=-1)
    np.fill_diagonal(dm, np.inf)
    dup = {ims[i]["name"] for i in np.where(dm.min(1) < 1e-4)[0]}

    # flags
    tr_rad = np.array([r["radius"] for r in recs if r["split"] == "train"])
    rad_m, rad_s = float(tr_rad.mean()), float(max(tr_rad.std(), 1e-4))
    tr_iou = np.array(
        [r["iou"] for r in recs if r["split"] == "train" and np.isfinite(r["iou"])]
    )
    mad = (
        float(np.median(np.abs(tr_iou - np.median(tr_iou))) * 1.4826)
        if len(tr_iou)
        else 0.0
    )
    rel_iou = float(np.median(tr_iou) - 4 * max(mad, 0.02)) if len(tr_iou) else 0.0
    flags = {}
    for r in recs:
        why = []
        if not r["size_ok"]:
            why.append("image_size!=camera_size")
        if not r["finite"]:
            why.append("nan_pose")
        if r["identity"]:
            why.append("identity_pose")
        if r["name"] in dup:
            why.append("duplicate_center")
        if r["look_angle"] > args.max_look_angle_deg:
            why.append(f"gaze_off_{r['look_angle']:.0f}deg")
        if abs(r["radius"] - rad_m) > max(3.5 * rad_s, 0.25 * rad_m):
            why.append("radius_outlier")
        if np.isfinite(r["iou"]) and (r["iou"] < args.min_iou or r["iou"] < rel_iou):
            why.append(f"low_iou_{r['iou']:.2f}")
        if np.isfinite(r["rot_err"]) and r["rot_err"] > args.max_rot_err_deg:
            why.append(f"rot_err_{r['rot_err']:.1f}deg")
        if r.get("loc_status") in ("failed", "low_score"):
            why.append(f"v2_{r['loc_status']}")
        if why:
            flags[r["name"]] = why

    # plots
    print("[Audit] writing plots ...")
    plot_3d(ims, ctx, set(flags), os.path.join(out, "01_3d_cameras_and_cloud.png"))
    if has_gt:
        plot_est_vs_gt(ims, ctx, recs, os.path.join(out, "02_est_vs_gt_cameras_3d.png"))
    plot_distributions(
        recs, reproj, args, os.path.join(out, "03_metric_distributions.png")
    )
    plot_hemisphere_map(
        recs, ims, ctx, has_gt, os.path.join(out, "04_hemisphere_error_map.png")
    )
    plot_error_vs_index(
        recs, has_gt, args, os.path.join(out, "05_error_vs_view_index.png")
    )
    plot_loc_confidence(
        recs, has_gt, args, os.path.join(out, "06_localization_confidence.png")
    )
    for s in SPLITS:
        rs = [r for r in recs if r["split"] == s]
        if rs:
            pick = [
                rs[k]
                for k in np.linspace(
                    0, len(rs) - 1, min(args.samples_per_split, len(rs)), dtype=int
                )
            ]
            render_grid(
                pick,
                ims_by_name,
                ctx,
                has_gt,
                f"'{s}' - evenly spaced views",
                os.path.join(out, f"07_overlay_{s}.png"),
            )
    key = (lambda r: -r["rot_err"]) if has_gt else (lambda r: r["iou"])
    worst = sorted([r for r in recs if np.isfinite(key(r))], key=key)[:8]
    render_grid(
        worst,
        ims_by_name,
        ctx,
        has_gt,
        f"Worst views ({len(flags)} flagged in total)",
        os.path.join(out, "08_worst_views.png"),
    )

    # csv + json + console
    cols = [
        "name",
        "split",
        "idx",
        "iou",
        "color_l1",
        "iou_gtpose",
        "color_gtpose",
        "rot_err",
        "trans_err",
        "radius",
        "look_angle",
        "loc_score",
        "loc_support",
        "loc_status",
    ]
    with open(os.path.join(out, "per_view_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["flags"])
        for r in recs:
            w.writerow(
                [
                    (
                        ""
                        if (isinstance(r.get(c), float) and not np.isfinite(r[c]))
                        else r.get(c, "")
                    )
                    for c in cols
                ]
                + [";".join(flags.get(r["name"], []))]
            )
    summary = {
        "cameras": len(cams),
        "images": len(ims),
        "points3D": len(xyz),
        **bad_cams,
        "negative_depth_obs": neg_depth,
        "flagged": flags,
        "splits": {},
    }
    print("\n=========================== POSE AUDIT ===========================")
    print(
        f"cameras={len(cams)} {bad_cams} | points={len(xyz):,} | neg-depth obs={neg_depth}"
    )
    if len(reproj):
        print(
            f"train reprojection: mean={reproj.mean():.3f}px median={np.median(reproj):.3f}px p95={np.percentile(reproj, 95):.3f}px"
        )
    for s in SPLITS:
        rs = [r for r in recs if r["split"] == s]
        if not rs:
            continue
        iou = np.array([r["iou"] for r in rs], float)
        line = f"[{s:5s}] n={len(rs):3d} IoU mean={np.nanmean(iou):.3f} min={np.nanmin(iou):.3f}"
        d = {
            "n": len(rs),
            "iou_mean": float(np.nanmean(iou)),
            "flagged": sum(r["name"] in flags for r in rs),
        }
        if has_gt:
            e = np.array([r["rot_err"] for r in rs], float)
            p = np.array([r["trans_err"] for r in rs], float)
            gi = np.array([r["iou_gtpose"] for r in rs], float)
            line += (
                f" | rot err deg mean={np.nanmean(e):.2f} med={np.nanmedian(e):.2f} p90={np.nanpercentile(e, 90):.2f} "
                f"max={np.nanmax(e):.2f} | pos %R med={np.nanmedian(p):.2f} | IoU@GTpose={np.nanmean(gi):.3f}"
            )
            d.update(
                rot_mean=float(np.nanmean(e)),
                rot_med=float(np.nanmedian(e)),
                rot_max=float(np.nanmax(e)),
            )
        print(line + f" | flagged={d['flagged']}")
        summary["splits"][s] = d
    print("==================================================================")
    with open(os.path.join(out, "verification_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"saved to {out}/")
    for fn in sorted(os.listdir(out)):
        print("  -", fn)


if __name__ == "__main__":
    main()
