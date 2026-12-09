#!/usr/bin/env python3
"""
compare_models_3d.py - Full 3D + image-space comparison between two COLMAP sparse models
of the same scene (e.g., MASt3R / DUSt3R export vs. COLMAP SfM), with optional Ground Truth.

Combines:
  1. Alignment-free pairwise relative rotation & baseline-direction errors.
  2. RANSAC + Umeyama Sim(3) alignment with 3D FOV frustum overlays, error vectors,
     point-cloud NN mismatch heatmaps, hemisphere coverage maps, and interactive Plotly 3D HTML.
  3. Z-buffered point-cloud rendering from both models onto the real images/masks to prove
     which model (COLMAP vs. MASt3R/DUSt3R) actually matches the visual silhouette & RGB.
  4. Optional NeRF-synthetic Ground Truth (--gt_dir) evaluation and split_info.json support.

Outputs (all in --output_dir):
  01_3d_frustums_and_clouds.png      4-angle 3D FOV frustums, gaze rays & aligned clouds
  02_3d_pose_error_vectors.png       3D camera error vectors & frustums coloured by rot error
  03_3d_pointcloud_mismatch.png      Bidirectional NN surface mismatch 3D heatmaps + histograms
  04_3d_hemisphere_error_map.png     Polar azimuth-elevation map of pose & silhouette errors
  05_interactive_3d_scene.html       Interactive Plotly 3D scene (toggle clouds, frustums, GT, NN err)
  06_per_image_and_splits.png        Per-image aligned/unaligned errors + split distributions
  07_pairwise_heatmaps.png           NxN relative rotation & baseline direction error matrices
  08_focal_and_reprojection.png      Focal length (f/W) stability + 2D-3D reprojection residuals
  09_render_audit_worst_views.png    (with --images_dir) Real image vs Model A vs Model B renders
  per_image_comparison.csv
  comparison_summary.json

Example (Colab / Slurm):
  python compare_models_3d.py \
      --a /path/output_mast3r/sparse/0  --label_a MASt3R \
      --b /path/output_colmap/sparse/0  --label_b COLMAP \
      --images_dir /path/output_mast3r/images \
      --mask_root /path/hotdog_mask \
      --gt_dir /path/hotdog \
      --output_dir /path/audit_mast3r_vs_colmap
"""

import argparse
import csv
import itertools
import json
import os
import struct

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
CAM_NAMES = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
}
SINGLE_FOCAL = {0, 2, 3, 8, 9}
SPLITS = ("train", "val", "test")
CA, CB, CGT = "#1f77b4", "#d62728", "#2ca02c"
SPLIT_MARKER = {"train": "o", "val": "^", "test": "s", "all": "o"}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "--a", required=True, help="Sparse dir A (e.g. MASt3R / DUSt3R sparse/0)"
    )
    p.add_argument(
        "--b",
        default=None,
        help="Optional sparse dir B (omit to generate self-comparison outputs for A)",
    )
    p.add_argument("--label_a", default="MASt3R/DUSt3R")
    p.add_argument("--label_b", default="COLMAP")
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--images_dir",
        default=None,
        help="Root folder containing images for render audit",
    )
    p.add_argument(
        "--mask_root",
        default=None,
        help="Optional foreground masks matching image paths",
    )
    p.add_argument(
        "--gt_dir",
        default=None,
        help="Optional dir with transforms_{train,val,test}.json",
    )
    p.add_argument(
        "--split_info",
        default=None,
        help="Optional split_info.json (auto-detected if nearby)",
    )
    p.add_argument(
        "--work_res",
        type=int,
        default=384,
        help="Long side (px) for z-buffered renders",
    )
    p.add_argument(
        "--max_points",
        type=int,
        default=200_000,
        help="Max points for KDTree NN metrics",
    )
    p.add_argument(
        "--plot_points",
        type=int,
        default=15_000,
        help="Max points rendered in 3D plots",
    )
    p.add_argument(
        "--frustum_scale",
        type=float,
        default=0.13,
        help="Frustum depth as fraction of camera radius",
    )
    p.add_argument("--ransac_iters", type=int, default=1500)
    p.add_argument(
        "--inlier_frac",
        type=float,
        default=0.05,
        help="RANSAC threshold as fraction of B radius",
    )
    p.add_argument("--ok_rot_deg", type=float, default=1.5)
    p.add_argument("--ok_pos_pct", type=float, default=1.5)
    p.add_argument(
        "--n_render_views",
        type=int,
        default=8,
        help="Number of worst views in 09_render_audit",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.b is None:
        args.b = args.a
        args.label_b = f"{args.label_a} (self)"
    return args


# ----------------------------------------------------------------------------
# COLMAP Readers (.bin with .txt fallback, including 2D tracks)
# ----------------------------------------------------------------------------
def _read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAM_NPARAMS[model]
            cams[cid] = dict(
                model=model,
                width=int(w),
                height=int(h),
                params=np.array(struct.unpack(f"<{k}d", f.read(8 * k)), np.float64),
            )
    return cams


def _read_images_bin(path):
    ims = []
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", f.read(64))
            name = bytearray()
            while (ch := f.read(1)) != b"\x00":
                name.extend(ch)
            n2 = struct.unpack("<Q", f.read(8))[0]
            pts2d = (
                np.frombuffer(f.read(n2 * 24), dtype=dt).copy()
                if n2 > 0
                else np.empty(0, dtype=dt)
            )
            ims.append((iid, (qw, qx, qy, qz), (tx, ty, tz), cid, name.decode(), pts2d))
    return ims


def _read_points_bin(path):
    pids, xyz, rgb = [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            p, x, y, z, r, g, b, _e, tl = struct.unpack("<Q3d3BdQ", f.read(51))
            f.seek(tl * 8, os.SEEK_CUR)
            pids.append(p)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return (
        np.array(pids, np.int64),
        np.array(xyz, np.float64).reshape(-1, 3),
        np.array(rgb, np.uint8).reshape(-1, 3),
    )


def _txt_lines(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def _read_cameras_txt(path):
    names = {v: k for k, v in CAM_NAMES.items()}
    cams = {}
    for l in _txt_lines(path):
        t = l.split()
        cams[int(t[0])] = dict(
            model=names[t[1]],
            width=int(t[2]),
            height=int(t[3]),
            params=np.array(t[4:], np.float64),
        )
    return cams


def _read_images_txt(path):
    L = _txt_lines(path)
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
    ims = []
    for i in range(0, len(L), 2):
        t = L[i].split()
        obs = L[i + 1].split() if (i + 1) < len(L) else []
        pts2d = np.array(
            [
                (float(obs[j]), float(obs[j + 1]), int(obs[j + 2]))
                for j in range(0, len(obs), 3)
            ],
            dtype=dt,
        )
        ims.append(
            (
                int(t[0]),
                tuple(map(float, t[1:5])),
                tuple(map(float, t[5:8])),
                int(t[8]),
                t[9],
                pts2d,
            )
        )
    return ims


def _read_points_txt(path):
    pids, xyz, rgb = [], [], []
    for l in _txt_lines(path):
        t = l.split()
        pids.append(int(t[0]))
        xyz.append(tuple(map(float, t[1:4])))
        rgb.append(tuple(map(int, t[4:7])))
    return (
        np.array(pids, np.int64),
        np.array(xyz, np.float64).reshape(-1, 3),
        np.array(rgb, np.uint8).reshape(-1, 3),
    )


def load_model(d):
    has_bin = os.path.exists(os.path.join(d, "images.bin"))
    ext = "bin" if has_bin else "txt"
    if not has_bin and not os.path.exists(os.path.join(d, "images.txt")):
        raise SystemExit(f"No images.bin or images.txt found in {d}")
    rc = _read_cameras_bin if has_bin else _read_cameras_txt
    ri = _read_images_bin if has_bin else _read_images_txt
    rp = _read_points_bin if has_bin else _read_points_txt

    cams = rc(os.path.join(d, f"cameras.{ext}"))
    raw = ri(os.path.join(d, f"images.{ext}"))
    pp = os.path.join(d, f"points3D.{ext}")
    if os.path.exists(pp):
        pids, xyz, rgb = rp(pp)
    else:
        pids, xyz, rgb = (
            np.zeros(0, np.int64),
            np.zeros((0, 3)),
            np.zeros((0, 3), np.uint8),
        )

    ims = {}
    for iid, (qw, qx, qy, qz), t, cid, name, pts2d in raw:
        R_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_vec = np.array(t, np.float64)
        R_c2w = R_w2c.T
        c_w = -R_c2w @ t_vec
        c2w = np.eye(4)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = c_w
        ims[name] = dict(
            id=iid,
            name=name,
            cam=cid,
            R_w2c=R_w2c,
            t_w2c=t_vec,
            R=R_c2w,
            c=c_w,
            c2w=c2w,
            pts2d=pts2d,
        )
    return dict(cams=cams, ims=ims, pids=pids, xyz=xyz, rgb=rgb)


def load_gt_transforms(gt_dir):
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
            c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV/COLMAP
            poses[f"{split}/{name}"] = c2w
            poses[name] = c2w
    return poses, fovx


def detect_split_map(args):
    candidates = [args.split_info] if args.split_info else []
    for base in (args.a, args.b):
        p = os.path.abspath(base)
        for _ in range(3):
            p = os.path.dirname(p)
            candidates.append(os.path.join(p, "split_info.json"))
    for c in candidates:
        if c and os.path.exists(c):
            with open(c) as f:
                data = json.load(f)
            if "splits" in data:
                print(f"[Splits] Loaded split mapping from {c}")
                return data["splits"]
    return {}


# ----------------------------------------------------------------------------
# Matching, Sim(3), Pairwise & Reprojection Geometry
# ----------------------------------------------------------------------------
def match_names(A, B):
    def keys(names, fn):
        out = {}
        for n in names:
            out.setdefault(fn(n), []).append(n)
        return {k: v[0] for k, v in out.items() if len(v) == 1}

    modes = [
        ("exact", lambda n: n),
        ("basename", lambda n: os.path.basename(n)),
        ("stem", lambda n: os.path.splitext(os.path.basename(n))[0]),
    ]
    for mode, fn in modes:
        ka, kb = keys(A, fn), keys(B, fn)
        common = sorted(set(ka) & set(kb))
        if len(common) >= 3:
            print(
                f"[Match] {len(common)} images matched by {mode} name (A={len(A)}, B={len(B)})"
            )
            return [
                (ka[k], kb[k], os.path.splitext(os.path.basename(ka[k]))[0])
                for k in common
            ]
    raise SystemExit("Fewer than 3 images in common between Model A and Model B.")


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var = (xs**2).sum(1).mean()
    if var < 1e-18:
        return None
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / var)
    return s, R, mu_d - s * R @ mu_s


def apply_sim3(sim, x):
    s, R, t = sim
    return s * x @ R.T + t


def robust_sim3(cA, cB, iters, thr, rng):
    n = len(cA)
    best, best_cnt = None, -1
    triples = list(itertools.combinations(range(n), 3))
    if len(triples) > iters:
        triples = [triples[i] for i in rng.choice(len(triples), iters, replace=False)]
    for tr in triples:
        sol = umeyama(cA[list(tr)], cB[list(tr)])
        if sol is None or sol[0] <= 0:
            continue
        cnt = int((np.linalg.norm(apply_sim3(sol, cA) - cB, axis=1) < thr).sum())
        if cnt > best_cnt:
            best, best_cnt = sol, cnt
    if best is None:
        raise SystemExit(
            "Sim(3) RANSAC failed (degenerate or collinear camera centres)."
        )
    for _ in range(6):
        inl = np.linalg.norm(apply_sim3(best, cA) - cB, axis=1) < thr
        if inl.sum() < 3:
            break
        sol = umeyama(cA[inl], cB[inl])
        if sol is None or sol[0] <= 0:
            break
        best = sol
    inl = np.linalg.norm(apply_sim3(best, cA) - cB, axis=1) < thr
    return best, inl


def rot_angle(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pairwise_errors(RA, cA, RB, cB):
    """Alignment-free pairwise relative rotation & baseline direction error (N, N) in deg."""
    relA = np.einsum("aki,bkj->abij", RA, RA)
    relB = np.einsum("aki,bkj->abij", RB, RB)
    tr = np.einsum("abij,abij->ab", relA, relB)
    rot = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))

    def dirs(R, c):
        diff = c[None, :, :] - c[:, None, :]
        d = np.einsum("aki,abk->abi", R, diff)
        return d / (np.linalg.norm(d, axis=2, keepdims=True) + 1e-12)

    dA, dB = dirs(RA, cA), dirs(RB, cB)
    dr = np.degrees(np.arccos(np.clip((dA * dB).sum(2), -1.0, 1.0)))
    np.fill_diagonal(rot, np.nan)
    np.fill_diagonal(dr, np.nan)
    return rot, dr


def focal_and_intrinsics(model, im):
    cam = model["cams"][im["cam"]]
    p = cam["params"]
    if cam["model"] in SINGLE_FOCAL:
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
    else:
        fx, fy = float(p[0]), float(p[1])
        cx, cy = float(p[2]), float(p[3])
    f_norm = 0.5 * (fx + fy) / cam["width"]
    aspect = cam["height"] / cam["width"]
    return f_norm, aspect, (fx, fy, cx, cy), cam


def compute_reproj_errors(model, im_list):
    if len(model["xyz"]) == 0:
        return np.empty(0), []
    order = np.argsort(model["pids"])
    pids_s = model["pids"][order]
    xyz_s = model["xyz"][order]

    all_err, per_im_med = [], []
    for im in im_list:
        p2 = im["pts2d"]
        v = p2["pid"] > 0 if len(p2) else np.zeros(0, bool)
        if not v.any():
            per_im_med.append(np.nan)
            continue
        q_pids = p2["pid"][v]
        idx = np.searchsorted(pids_s, q_pids)
        safe_idx = np.minimum(idx, len(pids_s) - 1)
        valid = (idx < len(pids_s)) & (pids_s[safe_idx] == q_pids)
        if not valid.any():
            per_im_med.append(np.nan)
            continue
        _, _, (fx, fy, cx, cy), _ = focal_and_intrinsics(model, im)
        w = xyz_s[safe_idx[valid]]
        c = w @ im["R_w2c"].T + im["t_w2c"]
        z = np.maximum(c[:, 2], 1e-8)
        pu = fx * c[:, 0] / z + cx
        pv = fy * c[:, 1] / z + cy
        err = np.hypot(p2["x"][v][valid] - pu, p2["y"][v][valid] - pv)
        all_err.append(err)
        per_im_med.append(float(np.median(err)))
    return (np.concatenate(all_err) if all_err else np.empty(0)), per_im_med


def hemisphere_angles(centers, centroid):
    d = centers - centroid
    up = d.mean(0)
    up /= np.linalg.norm(up) + 1e-12
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = np.cross(up, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(up, ex)
    dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    elev = np.degrees(np.arcsin(np.clip(dn @ up, -1.0, 1.0)))
    azim = np.degrees(np.arctan2(dn @ ey, dn @ ex))
    return azim, elev


# ----------------------------------------------------------------------------
# Z-Buffered Point-Cloud Rendering (Image-Space Verification)
# ----------------------------------------------------------------------------
def render_cloud(R_c2w, c_w, f_xy, cxy, W, H, xyz, rgb):
    """Z-buffered 2x2 splat onto (H, W) array (row=v, col=u)."""
    if len(xyz) == 0:
        return (
            np.zeros((H, W, 3), np.uint8),
            np.zeros((H, W), bool),
            np.zeros((H, W), bool),
        )
    cam = (xyz - c_w) @ R_c2w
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
            img[v[ins], u[ins]] = col[ins]  # row = v (Y), col = u (X)
            occ[v[ins], u[ins]] = 1
    closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img, occ > 0, closed > 0


def load_image_and_mask(name_candidates, images_dir, mask_root, target_W, target_H):
    gt_rgb = None
    for cand in name_candidates:
        p = os.path.join(images_dir, cand)
        if os.path.exists(p):
            with Image.open(p) as im:
                gt_rgb = cv2.resize(
                    np.asarray(im.convert("RGB")),
                    (target_W, target_H),
                    interpolation=cv2.INTER_AREA,
                )
            break
    gt_mask = None
    if mask_root:
        for cand in name_candidates:
            mp = os.path.join(mask_root, cand)
            if os.path.exists(mp):
                m = np.asarray(Image.open(mp).convert("L"))
                gt_mask = (
                    cv2.resize(m, (target_W, target_H), interpolation=cv2.INTER_NEAREST)
                    > 127
                )
                break
    if gt_mask is None and gt_rgb is not None:
        border = np.concatenate([gt_rgb[0], gt_rgb[-1], gt_rgb[:, 0], gt_rgb[:, -1]])
        bg = np.median(border, axis=0)
        gt_mask = np.linalg.norm(gt_rgb.astype(np.float32) - bg, axis=-1) > 15
    return gt_rgb, gt_mask


def score_render(render, occ_raw, occ_closed, gt_rgb, gt_mask):
    if gt_mask is None:
        return np.nan, np.nan
    inter = int((occ_closed & gt_mask).sum())
    union = int((occ_closed | gt_mask).sum())
    iou = inter / max(union, 1)
    both = occ_raw & gt_mask
    if gt_rgb is None or both.sum() < 50:
        col_l1 = np.nan
    else:
        col_l1 = float(
            np.abs(
                render[both].astype(np.float32) - gt_rgb[both].astype(np.float32)
            ).mean()
            / 255.0
        )
    return float(iou), col_l1


# ----------------------------------------------------------------------------
# 3D Frustum & Visualization Helpers
# ----------------------------------------------------------------------------
def build_frustum_segments(R_all, c_all, f_norm_all, aspect_all, depth):
    segments, plotly_pts = [], []
    nan_row = np.full((1, 3), np.nan)
    for R, c, fn, asp in zip(R_all, c_all, f_norm_all, aspect_all):
        fn_safe = max(float(fn), 0.1)
        hw = 0.5 * depth / fn_safe
        hh = hw * float(asp)
        v_cam = np.array(
            [
                [0.0, 0.0, 0.0],
                [-hw, -hh, depth],
                [hw, -hh, depth],
                [hw, hh, depth],
                [-hw, hh, depth],
                [0.0, -1.35 * hh, depth],  # camera "up" indicator triangle
            ]
        )
        v_w = v_cam @ R.T + c
        edges = [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 1),
            (1, 5),
            (2, 5),
        ]
        for i, j in edges:
            segments.append(np.stack([v_w[i], v_w[j]], axis=0))
            plotly_pts.extend([v_w[[i, j]], nan_row])
    return segments, (np.vstack(plotly_pts) if plotly_pts else np.zeros((0, 3)))


def style_3d_ax(ax, pts):
    pts = np.asarray(pts)
    mid = (pts.max(0) + pts.min(0)) / 2.0
    r = max((pts.max(0) - pts.min(0)).max() / 2.0, 1e-6)
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)
    ax.set_box_aspect((1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.5))
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 0.45)
        axis._axinfo["grid"]["linestyle"] = "--"
    ax.tick_params(labelsize=7, pad=1)


VIEWS_4 = [
    ("Isometric", 25, -55),
    ("Top-down", 89, -90),
    ("Side (XZ)", 5, -90),
    ("Front (YZ)", 5, 0),
]


def plot_3d_frustums_and_clouds(
    cA,
    cB,
    RA,
    RB,
    fa,
    fb,
    aspA,
    aspB,
    xyzA,
    rgbA,
    xyzB,
    rgbB,
    cGT,
    RGT,
    centroid,
    frustum_depth,
    la,
    lb,
    path,
):
    fig = plt.figure(figsize=(17, 14), dpi=140)
    all_pts = [cA, cB] + ([cGT] if len(cGT) else [])
    allp = np.vstack(all_pts)

    segsA, _ = build_frustum_segments(RA, cA, fa, aspA, frustum_depth)
    segsB, _ = build_frustum_segments(RB, cB, fb, aspB, frustum_depth)
    err_segs = [np.stack([a, b], axis=0) for a, b in zip(cA, cB)]
    ray_len = frustum_depth * 2.2

    for pi, (title, el, az) in enumerate(VIEWS_4, 1):
        ax = fig.add_subplot(2, 2, pi, projection="3d")
        if len(xyzB):
            ax.scatter(*xyzB.T, c=rgbB / 255.0, s=2.2, alpha=0.68, depthshade=False)
        if len(xyzA):
            tint = (
                (rgbA / 255.0 * 0.6 + np.array([0.12, 0.47, 0.71]) * 0.4)
                if len(rgbA)
                else CA
            )
            ax.scatter(*xyzA.T, c=tint, s=1.0, alpha=0.28, depthshade=False)

        ax.scatter(
            *centroid, c="magenta", marker="X", s=90, label="cloud centroid", zorder=10
        )
        ax.add_collection3d(
            Line3DCollection(segsA, colors=CA, linewidths=0.85, alpha=0.85)
        )
        ax.add_collection3d(
            Line3DCollection(segsB, colors=CB, linewidths=0.95, alpha=0.85)
        )
        ax.add_collection3d(
            Line3DCollection(
                err_segs, colors="k", linewidths=0.7, linestyles=":", alpha=0.65
            )
        )

        step = max(1, len(cB) // 20)
        ax.quiver(
            *cB[::step].T,
            *RB[::step, :, 2].T,
            length=ray_len,
            color=CB,
            alpha=0.35,
            lw=0.8,
        )
        ax.scatter(*cA.T, c=CA, marker="o", s=18, label=f"{la} (aligned)")
        ax.scatter(*cB.T, c=CB, marker="^", s=20, label=f"{lb}")

        if len(cGT):
            segsGT, _ = build_frustum_segments(
                RGT, cGT, fb[: len(cGT)], aspB[: len(cGT)], frustum_depth * 0.9
            )
            ax.add_collection3d(
                Line3DCollection(segsGT, colors=CGT, linewidths=0.8, alpha=0.75)
            )
            ax.scatter(*cGT.T, c=CGT, marker="s", s=16, label="Ground Truth")

        style_3d_ax(ax, allp)
        ax.view_init(elev=el, azim=az)
        ax.set_title(title, fontweight="bold", fontsize=11)
        if pi == 1:
            ax.legend(fontsize=8, loc="upper left", framealpha=0.9)

    fig.suptitle(
        f"3D Comparison: {la} (aligned) vs {lb}\n"
        f"Blue = {la}, Red = {lb}, Dotted lines = pose displacement",
        fontweight="bold",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path)
    plt.close(fig)


def plot_3d_error_vectors(
    cA, cB, RA, RB, fa, fb, aspA, aspB, frustum_depth, rot_err, inl, names, la, lb, path
):
    fig = plt.figure(figsize=(16, 7.5), dpi=140)
    allp = np.vstack([cA, cB])
    segsB, _ = build_frustum_segments(RB, cB, fb, aspB, frustum_depth * 0.85)
    norm = plt.Normalize(vmin=0.0, vmax=10.0)
    cmap = plt.cm.turbo

    for pi, (t, el, az) in enumerate(
        [("Isometric", 25, -55), ("Top-down", 89, -90)], 1
    ):
        ax = fig.add_subplot(1, 2, pi, projection="3d")
        ax.add_collection3d(
            Line3DCollection(segsB, colors="gray", linewidths=0.6, alpha=0.35)
        )
        for k, (a, b) in enumerate(zip(cA, cB)):
            col = cmap(norm(rot_err[k]))
            ax.plot(*zip(a, b), color=col, lw=2.2)
            seg_k, _ = build_frustum_segments(
                RA[k : k + 1],
                cA[k : k + 1],
                fa[k : k + 1],
                aspA[k : k + 1],
                frustum_depth * 0.85,
            )
            ax.add_collection3d(
                Line3DCollection(seg_k, colors=[col], linewidths=1.1, alpha=0.9)
            )
            ax.scatter(*b, c="k", s=14)
            ax.scatter(*a, c=[col], s=26, marker="o" if inl[k] else "x")
            if rot_err[k] > 2.0 or not inl[k]:
                ax.text(*b, f" {names[k]}", fontsize=6.5, color="#111111")

        style_3d_ax(ax, allp)
        ax.view_init(elev=el, azim=az)
        ax.set_title(
            f"{t}: black dot = {lb}, coloured frustum = {la} (x = RANSAC outlier)",
            fontsize=9.5,
            fontweight="bold",
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, shrink=0.65, pad=0.04)
    cbar.set_label("Aligned rotation error (deg, clipped at 10°)")
    plt.tight_layout(rect=[0, 0, 0.92, 1])
    fig.savefig(path)
    plt.close(fig)


def plot_cloud_mismatch(Pa, da, Pb, db, la, lb, scale, path):
    fig = plt.figure(figsize=(18, 11), dpi=120)
    for row, (P, d, title) in enumerate(
        (
            (Pb, db, f"{lb} cloud -> nearest {la} point"),
            (Pa, da, f"{la} cloud -> nearest {lb} point"),
        )
    ):
        vmax = 0.10
        rel = np.clip(d / scale, 0, vmax)
        ax3d_last, sc_last = None, None
        for col, (tt, el, az) in enumerate(
            [("Isometric", 25, -55), ("Top-down", 89, -90)]
        ):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            sc = ax.scatter(
                *P.T, c=rel, cmap="turbo", s=2.2, vmin=0, vmax=vmax, depthshade=False
            )
            style_3d_ax(ax, np.vstack([Pa, Pb]))
            ax.view_init(elev=el, azim=az)
            ax.set_title(f"{title}\n{tt}", fontsize=9, fontweight="bold")
            ax3d_last, sc_last = ax, sc
        plt.colorbar(
            sc_last, ax=ax3d_last, shrink=0.75, pad=0.08, label="dist / radius (0-0.10)"
        )

        ax_h = fig.add_subplot(2, 3, row * 3 + 3)
        pct = d / scale * 100.0
        ax_h.hist(np.clip(pct, 0, 30), bins=60, color="#555555")
        ax_h.axvline(
            np.median(pct), color="r", ls="--", label=f"median={np.median(pct):.2f}%"
        )
        ax_h.axvline(
            np.percentile(pct, 90),
            color="orange",
            ls=":",
            label=f"p90={np.percentile(pct, 90):.2f}%",
        )
        ax_h.set_xlabel("Nearest-neighbour distance (% of scene radius)")
        ax_h.legend()
        ax_h.grid(True, ls="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_hemisphere_map(cB, centroid, splits, names, rot_err, iou_a, iou_b, path):
    az, el = hemisphere_angles(cB, centroid)
    panels = [("Aligned rotation error A vs B (deg)", rot_err, 0, 10)]
    if np.isfinite(iou_a).any():
        panels.append(("1 - Silhouette IoU (Model A)", 1.0 - iou_a, 0, 0.5))
    if np.isfinite(iou_b).any():
        panels.append(("1 - Silhouette IoU (Model B)", 1.0 - iou_b, 0, 0.5))

    fig = plt.figure(figsize=(6.8 * len(panels), 6.8), dpi=130)
    for pi, (title, vals, lo, hi) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), pi, projection="polar")
        sc = None
        for s in sorted(set(splits)):
            m = np.array([sp == s for sp in splits])
            if m.any():
                sc = ax.scatter(
                    np.radians(az[m]),
                    90 - el[m],
                    c=vals[m],
                    cmap="turbo",
                    vmin=lo,
                    vmax=hi,
                    marker=SPLIT_MARKER.get(s, "o"),
                    s=55,
                    edgecolors="k",
                    linewidths=0.4,
                    label=s,
                )
        for nm, a, e, v in zip(names, az, el, vals):
            if np.isfinite(v) and v > lo + 0.25 * (hi - lo):
                ax.annotate(
                    nm,
                    (np.radians(a), 90 - e),
                    fontsize=6.5,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set_rlim(0, 90)
        ax.set_title(
            f"{title}\n(centre = zenith, rim = horizon)", fontweight="bold", fontsize=10
        )
        ax.legend(loc="lower left", fontsize=8)
        if sc is not None:
            plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.08)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_interactive_3d(
    cA,
    cB,
    RA,
    RB,
    fa,
    fb,
    aspA,
    aspB,
    xyzA,
    rgbA,
    xyzB,
    rgbB,
    cGT,
    RGT,
    nn_dist_a2b,
    cloud_scale,
    frustum_depth,
    rot_err,
    pos_err,
    med_pr_rot,
    iou_a,
    iou_b,
    inl,
    names,
    splits,
    la,
    lb,
    path,
):
    if not HAS_PLOTLY:
        print(
            "[Plot] plotly not installed; skipping 05_interactive_3d_scene.html (pip install plotly)"
        )
        return

    fig = go.Figure()

    # Layer 1: Model B (COLMAP) Cloud
    if len(xyzB):
        cols_b = [f"rgb({r},{g},{b})" for r, g, b in rgbB] if len(rgbB) else CB
        fig.add_trace(
            go.Scatter3d(
                x=xyzB[:, 0],
                y=xyzB[:, 1],
                z=xyzB[:, 2],
                mode="markers",
                name=f"{lb} Cloud RGB ({len(xyzB):,} pts)",
                marker=dict(size=2.2, color=cols_b, opacity=0.82),
                hoverinfo="skip",
            )
        )

    # Layer 2: Model A (MASt3R/DUSt3R) Cloud (RGB)
    if len(xyzA):
        cols_a = [f"rgb({r},{g},{b})" for r, g, b in rgbA] if len(rgbA) else CA
        fig.add_trace(
            go.Scatter3d(
                x=xyzA[:, 0],
                y=xyzA[:, 1],
                z=xyzA[:, 2],
                mode="markers",
                name=f"{la} Cloud RGB ({len(xyzA):,} pts)",
                marker=dict(size=1.8, color=cols_a, opacity=0.55),
                hoverinfo="skip",
            )
        )
        # Layer 3: Model A Cloud coloured by NN distance to B (toggleable)
        if nn_dist_a2b is not None and cloud_scale is not None:
            rel_pct = np.clip(nn_dist_a2b / cloud_scale * 100.0, 0, 15.0)
            fig.add_trace(
                go.Scatter3d(
                    x=xyzA[:, 0],
                    y=xyzA[:, 1],
                    z=xyzA[:, 2],
                    mode="markers",
                    name=f"{la} Cloud NN Error (% radius)",
                    visible="legendonly",
                    marker=dict(
                        size=2.0,
                        color=rel_pct,
                        colorscale="Turbo",
                        cmin=0,
                        cmax=10,
                        colorbar=dict(title="NN Err (%R)", x=1.02, len=0.42, y=0.22),
                        opacity=0.85,
                    ),
                    hovertemplate="NN dist: %{marker.color:.2f}% radius<extra></extra>",
                )
            )

    # Layer 4 & 5: Camera Frustums
    _, f_pts_B = build_frustum_segments(RB, cB, fb, aspB, frustum_depth)
    _, f_pts_A = build_frustum_segments(RA, cA, fa, aspA, frustum_depth)
    fig.add_trace(
        go.Scatter3d(
            x=f_pts_B[:, 0],
            y=f_pts_B[:, 1],
            z=f_pts_B[:, 2],
            mode="lines",
            name=f"{lb} Frustums",
            line=dict(color=CB, width=2.5),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=f_pts_A[:, 0],
            y=f_pts_A[:, 1],
            z=f_pts_A[:, 2],
            mode="lines",
            name=f"{la} Frustums (aligned)",
            line=dict(color=CA, width=2.5),
            hoverinfo="skip",
        )
    )

    # Optional Layer 6: Ground Truth Frustums + Centres
    if len(cGT):
        _, f_pts_GT = build_frustum_segments(
            RGT, cGT, fb[: len(cGT)], aspB[: len(cGT)], frustum_depth * 0.9
        )
        fig.add_trace(
            go.Scatter3d(
                x=f_pts_GT[:, 0],
                y=f_pts_GT[:, 1],
                z=f_pts_GT[:, 2],
                mode="lines",
                name="Ground Truth Frustums",
                line=dict(color=CGT, width=2.2),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=cGT[:, 0],
                y=cGT[:, 1],
                z=cGT[:, 2],
                mode="markers",
                name="Ground Truth Centres",
                marker=dict(size=4.5, color=CGT, symbol="square"),
                hoverinfo="skip",
            )
        )

    # Layer 7 & 8: Camera Centres with diagnostic hover tooltips
    hover_A = [
        f"<b>{names[k]}</b> [{splits[k]}] ({la})<br>"
        f"RANSAC Inlier: {'Yes' if inl[k] else 'NO (Outlier)'}<br>"
        f"Aligned rot err: {rot_err[k]:.2f}° | pos err: {pos_err[k]:.2f}% R<br>"
        f"Median rel-rot err: {med_pr_rot[k]:.2f}°<br>"
        f"Render IoU ({la} vs {lb}): {iou_a[k]:.3f} vs {iou_b[k]:.3f}<br>"
        f"f/W: {fa[k]:.4f}"
        for k in range(len(names))
    ]
    hover_B = [
        f"<b>{names[k]}</b> [{splits[k]}] ({lb})<br>"
        f"Render IoU: {iou_b[k]:.3f} | f/W: {fb[k]:.4f}"
        for k in range(len(names))
    ]

    fig.add_trace(
        go.Scatter3d(
            x=cB[:, 0],
            y=cB[:, 1],
            z=cB[:, 2],
            mode="markers",
            name=f"{lb} Centres",
            marker=dict(size=4.5, color=CB, symbol="diamond"),
            text=hover_B,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=cA[:, 0],
            y=cA[:, 1],
            z=cA[:, 2],
            mode="markers",
            name=f"{la} Centres (coloured by rot err)",
            marker=dict(
                size=5.8,
                color=np.clip(rot_err, 0, 10),
                colorscale="Turbo",
                cmin=0,
                cmax=10,
                colorbar=dict(title="Rot Err (°)", x=1.02, len=0.42, y=0.78),
                symbol=["circle" if ok else "x" for ok in inl],
            ),
            text=hover_A,
            hoverinfo="text",
        )
    )

    # Layer 9: Pose Error Vectors
    err_lines, nan_row = [], np.full((1, 3), np.nan)
    for a, b in zip(cA, cB):
        err_lines.extend([a.reshape(1, 3), b.reshape(1, 3), nan_row])
    err_arr = np.vstack(err_lines)
    fig.add_trace(
        go.Scatter3d(
            x=err_arr[:, 0],
            y=err_arr[:, 1],
            z=err_arr[:, 2],
            mode="lines",
            name="Pose Error Vectors",
            line=dict(color="rgba(50,50,50,0.65)", width=2, dash="dot"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=f"Interactive 3D Sparse Comparison: {la} vs {lb} (click legend items to toggle layers)",
        scene=dict(
            aspectmode="data",
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            bgcolor="rgb(248,249,251)",
        ),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.88)"),
        margin=dict(l=0, r=0, t=45, b=0),
    )
    fig.write_html(path, include_plotlyjs="cdn")


# ----------------------------------------------------------------------------
# 2D Metric & Render Audit Plots
# ----------------------------------------------------------------------------
def plot_per_image_and_splits(
    names, splits, rot, pos, pr_rot, pr_dir, iou_a, iou_b, la, lb, args, path
):
    x = np.arange(len(names))
    has_iou = np.isfinite(iou_a).any() or np.isfinite(iou_b).any()
    nrows = 5 if has_iou else 4
    fig, ax = plt.subplots(
        nrows,
        1,
        figsize=(max(11, 0.45 * len(names)), 3.0 * nrows),
        dpi=120,
        sharex=True,
    )

    ax[0].bar(x, rot, color="#9467bd")
    ax[0].axhline(args.ok_rot_deg, color="r", ls="--")
    ax[0].set_ylabel("deg")
    ax[0].set_title(f"Aligned Rotation Error ({la} vs {lb})", fontweight="bold")

    ax[1].bar(x, pos, color="#8c564b")
    ax[1].axhline(args.ok_pos_pct, color="r", ls="--")
    ax[1].set_ylabel("% radius")
    ax[1].set_title("Aligned Camera-Centre Position Error", fontweight="bold")

    ax[2].bar(x, pr_rot, color="#17becf")
    ax[2].set_ylabel("deg")
    ax[2].set_title(
        "Median Pairwise Relative-Rotation Error (Alignment-FREE)", fontweight="bold"
    )

    ax[3].bar(x, pr_dir, color="#bcbd22")
    ax[3].set_ylabel("deg")
    ax[3].set_title(
        "Median Pairwise Baseline-Direction Error (Alignment-FREE)", fontweight="bold"
    )

    if has_iou:
        ax[4].plot(x, iou_a, "o-", color=CA, lw=1.2, ms=4, label=f"{la} render IoU")
        ax[4].plot(x, iou_b, "^-", color=CB, lw=1.2, ms=4, label=f"{lb} render IoU")
        ax[4].axhline(0.80, color="gray", ls="--", alpha=0.6)
        ax[4].set_ylim(0, 1.05)
        ax[4].set_ylabel("Silhouette IoU")
        ax[4].set_title(
            "Image-Space Point Cloud Render Silhouette IoU (Higher = Better Fit to Real Mask)",
            fontweight="bold",
        )
        ax[4].legend(loc="lower right")

    tick_labels = [
        f"{nm} ({sp[0]})" if sp != "all" else nm for nm, sp in zip(names, splits)
    ]
    ax[-1].set_xticks(x)
    ax[-1].set_xticklabels(tick_labels, rotation=90, fontsize=7)
    for a in ax:
        a.grid(True, ls="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pair_heatmaps(rot, dr, names, path):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7), dpi=120)
    for a, M, t in (
        (ax[0], rot, "Relative rotation error (deg)"),
        (ax[1], dr, "Baseline direction error (deg)"),
    ):
        vmax = min(max(np.nanpercentile(M, 95), 1.0), 45.0)
        im = a.imshow(M, cmap="turbo", vmin=0, vmax=vmax)
        a.set_title(
            f"{t}\n(row = ref view, col = target view; bright row = bad image)",
            fontweight="bold",
        )
        a.set_xticks(range(len(names)))
        a.set_yticks(range(len(names)))
        a.set_xticklabels(names, rotation=90, fontsize=6)
        a.set_yticklabels(names, fontsize=6)
        plt.colorbar(im, ax=a, shrink=0.8)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_focal_and_reproj(names, fa, fb, repA, repB, la, lb, path):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5), dpi=120)
    ax[0].scatter(fa, fb, c="k", s=24, alpha=0.8)
    lo, hi = min(fa.min(), fb.min()), max(fa.max(), fb.max())
    ax[0].plot([lo, hi], [lo, hi], "r--", label="y = x")
    ax[0].set_xlabel(f"{la}  f / width")
    ax[0].set_ylabel(f"{lb}  f / width")
    ax[0].set_title("Normalised Focal Length Scatter", fontweight="bold")
    ax[0].legend()
    ax[0].grid(True, ls="--", alpha=0.35)

    x = np.arange(len(names))
    ax[1].plot(x, fa, "o-", color=CA, ms=4, label=la)
    ax[1].plot(x, fb, "^-", color=CB, ms=4, label=lb)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names, rotation=90, fontsize=6)
    ax[1].set_ylabel("f / width")
    ax[1].set_title("Per-Image f / width (Flat = Shared Camera)", fontweight="bold")
    ax[1].legend()
    ax[1].grid(True, ls="--", alpha=0.35)

    if len(repA) or len(repB):
        if len(repA):
            ax[2].hist(
                np.clip(repA, 0, 10),
                bins=40,
                alpha=0.55,
                color=CA,
                label=f"{la} (med={np.median(repA):.2f}px)",
            )
        if len(repB):
            ax[2].hist(
                np.clip(repB, 0, 10),
                bins=40,
                alpha=0.55,
                color=CB,
                label=f"{lb} (med={np.median(repB):.2f}px)",
            )
        ax[2].set_xlabel("2D-3D reprojection error (px, clipped at 10)")
        ax[2].set_title("Track Reprojection Residual Distribution", fontweight="bold")
        ax[2].legend()
        ax[2].grid(True, ls="--", alpha=0.35)
    else:
        ax[2].text(
            0.5, 0.5, "No 2D-3D tracks stored in images.bin", ha="center", va="center"
        )
        ax[2].axis("off")

    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_render_audit(
    chosen_indices,
    pairs,
    IA,
    IB,
    MA,
    MB,
    sim,
    work_res,
    images_dir,
    mask_root,
    rot_err,
    iou_a,
    iou_b,
    col_a,
    col_b,
    la,
    lb,
    path,
):
    if not chosen_indices or not images_dir:
        return
    fig, axes = plt.subplots(
        len(chosen_indices),
        4,
        figsize=(13.5, 3.3 * len(chosen_indices)),
        dpi=115,
        squeeze=False,
    )
    for row_i, k in enumerate(chosen_indices):
        nameA, nameB, stem = pairs[k]
        imA, imB = IA[k], IB[k]
        _, _, (fxA, fyA, cxA, cyA), camA = focal_and_intrinsics(MA, imA)
        _, _, (fxB, fyB, cxB, cyB), camB = focal_and_intrinsics(MB, imB)

        Ww = work_res
        Hw = int(round(camB["height"] * Ww / camB["width"]))
        gt_rgb, gt_mask = load_image_and_mask(
            [nameB, nameA], images_dir, mask_root, Ww, Hw
        )
        if gt_rgb is None:
            continue

        sxA, syA = Ww / camA["width"], Hw / camA["height"]
        sxB, syB = Ww / camB["width"], Hw / camB["height"]
        rA, _, occA = render_cloud(
            imA["R"],
            imA["c"],
            (fxA * sxA, fyA * syA),
            (cxA * sxA, cyA * syA),
            Ww,
            Hw,
            MA["xyz"],
            MA["rgb"],
        )
        rB, _, occB = render_cloud(
            imB["R"],
            imB["c"],
            (fxB * sxB, fyB * syB),
            (cxB * sxB, cyB * syB),
            Ww,
            Hw,
            MB["xyz"],
            MB["rgb"],
        )

        # Overlap comparison against GT mask:
        # Green = both A & B match mask | Blue = only A matches | Red = only B matches | Yellow = both miss mask
        comp = np.zeros((Hw, Ww, 3), np.uint8)
        if gt_mask is not None:
            comp[gt_mask & occA & occB] = (45, 210, 80)
            comp[gt_mask & occA & ~occB] = (40, 130, 250)
            comp[gt_mask & ~occA & occB] = (240, 60, 60)
            comp[gt_mask & ~occA & ~occB] = (240, 210, 50)
        else:
            comp[occA & occB] = (45, 210, 80)
            comp[occA & ~occB] = (40, 130, 250)
            comp[~occA & occB] = (240, 60, 60)

        a = axes[row_i]
        a[0].imshow(gt_rgb)
        a[0].set_title(
            f"{stem}\nReal Image (rot diff={rot_err[k]:.1f}°)",
            fontsize=8.5,
            fontweight="bold",
        )
        a[1].imshow(rA)
        a[1].set_title(
            f"{la} Render\nIoU={iou_a[k]:.3f} | RGB L1={col_a[k]:.3f}", fontsize=8.5
        )
        a[2].imshow(rB)
        a[2].set_title(
            f"{lb} Render\nIoU={iou_b[k]:.3f} | RGB L1={col_b[k]:.3f}", fontsize=8.5
        )
        a[3].imshow(comp)
        a[3].set_title("Silhouette Audit\nGreen=Both Blue=OnlyA Red=OnlyB", fontsize=8)
        for ax_cell in a:
            ax_cell.axis("off")

    fig.suptitle(
        "Image-Space Render Audit (Worst Disagreements): Which Model Fits the Pixels?",
        fontweight="bold",
        y=1.0,
    )
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main Pipeline
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(f"outputs/{args.output_dir}/", exist_ok=True)
    la, lb = args.label_a, args.label_b

    MA = load_model(args.a)
    MB = load_model(args.b)
    split_map = detect_split_map(args)
    print(
        f"[Load] {la}: {len(MA['ims'])} imgs, {len(MA['cams'])} cams, {len(MA['xyz']):,} pts"
    )
    print(
        f"[Load] {lb}: {len(MB['ims'])} imgs, {len(MB['cams'])} cams, {len(MB['xyz']):,} pts"
    )

    pairs = match_names(MA["ims"], MB["ims"])
    names = [p[2] for p in pairs]
    splits = [
        split_map.get(
            p[0], split_map.get(p[1], p[0].split("/")[0] if "/" in p[0] else "all")
        )
        for p in pairs
    ]
    n = len(pairs)
    IA = [MA["ims"][p[0]] for p in pairs]
    IB = [MB["ims"][p[1]] for p in pairs]
    RA, cA = np.stack([i["R"] for i in IA]), np.stack([i["c"] for i in IA])
    RB, cB = np.stack([i["R"] for i in IB]), np.stack([i["c"] for i in IB])

    # 1. Alignment-free pairwise errors
    pr_rot, pr_dir = pairwise_errors(RA, cA, RB, cB)
    med_pr_rot = np.nanmedian(pr_rot, axis=1)
    med_pr_dir = np.nanmedian(pr_dir, axis=1)

    # 2. Robust Sim(3) alignment (A -> B)
    radiusB = float(np.mean(np.linalg.norm(cB - cB.mean(0), axis=1)))
    sim, inl = robust_sim3(cA, cB, args.ransac_iters, args.inlier_frac * radiusB, rng)
    s, R_sim, t_sim = sim
    cA_al = apply_sim3(sim, cA)
    RA_al = np.einsum("ij,njk->nik", R_sim, RA)
    rot_err = np.array([rot_angle(RA_al[k], RB[k]) for k in range(n)])
    pos_err = np.linalg.norm(cA_al - cB, axis=1) / max(radiusB, 1e-8) * 100.0
    print(f"[Align] Sim(3) scale={s:.5f} | RANSAC inliers={int(inl.sum())}/{n}")

    # 3. Optional Ground Truth alignment (GT -> B frame for 3D overlay)
    cGT_in_B, RGT_in_B = np.zeros((0, 3)), np.zeros((0, 3, 3))
    gt_rot_err_A, gt_rot_err_B = np.full(n, np.nan), np.full(n, np.nan)
    if args.gt_dir:
        gt_poses, _ = load_gt_transforms(args.gt_dir)
        matched_gt = [
            (k, gt_poses[p[1]])
            for k, p in enumerate(pairs)
            if p[1] in gt_poses or p[0] in gt_poses
        ]
        if len(matched_gt) >= 4:
            idxs = [m[0] for m in matched_gt]
            c_gt_raw = np.array([m[1][:3, 3] for m in matched_gt])
            R_gt_raw = np.array([m[1][:3, :3] for m in matched_gt])
            sim_gt_to_b = umeyama(c_gt_raw, cB[idxs])
            if sim_gt_to_b is not None:
                cGT_in_B = apply_sim3(sim_gt_to_b, c_gt_raw)
                RGT_in_B = np.einsum("ij,njk->nik", sim_gt_to_b[1], R_gt_raw)
                for idx_i, k in enumerate(idxs):
                    gt_rot_err_A[k] = rot_angle(RA_al[k], RGT_in_B[idx_i])
                    gt_rot_err_B[k] = rot_angle(RB[k], RGT_in_B[idx_i])
                print(
                    f"[GT] Matched {len(idxs)} GT poses | Median rot err vs GT: "
                    f"{la}={np.nanmedian(gt_rot_err_A):.2f}°, {lb}={np.nanmedian(gt_rot_err_B):.2f}°"
                )

    # 4. Focal lengths & 2D-3D reprojection errors
    fa_info = [focal_and_intrinsics(MA, i) for i in IA]
    fb_info = [focal_and_intrinsics(MB, i) for i in IB]
    fa = np.array([x[0] for x in fa_info])
    fb = np.array([x[0] for x in fb_info])
    aspA = np.array([x[1] for x in fa_info])
    aspB = np.array([x[1] for x in fb_info])
    f_rel = fb / np.maximum(fa, 1e-8)
    repA, _ = compute_reproj_errors(MA, IA)
    repB, _ = compute_reproj_errors(MB, IB)

    # 5. Image-space z-buffered rendering audit (if --images_dir given)
    iou_a, iou_b = np.full(n, np.nan), np.full(n, np.nan)
    col_a, col_b = np.full(n, np.nan), np.full(n, np.nan)
    if args.images_dir:
        print("[Render] Projecting Model A & Model B point clouds onto real images ...")
        for k in range(n):
            nameA, nameB, _ = pairs[k]
            _, _, (fxA, fyA, cxA, cyA), camA = fa_info[k]
            _, _, (fxB, fyB, cxB, cyB), camB = fb_info[k]
            Ww = args.work_res
            Hw = int(round(camB["height"] * Ww / camB["width"]))
            gt_rgb, gt_mask = load_image_and_mask(
                [nameB, nameA], args.images_dir, args.mask_root, Ww, Hw
            )
            if gt_rgb is None and gt_mask is None:
                continue
            sxA, syA = Ww / camA["width"], Hw / camA["height"]
            sxB, syB = Ww / camB["width"], Hw / camB["height"]
            rA, rawA, occA = render_cloud(
                IA[k]["R"],
                IA[k]["c"],
                (fxA * sxA, fyA * syA),
                (cxA * sxA, cyA * syA),
                Ww,
                Hw,
                MA["xyz"],
                MA["rgb"],
            )
            rB, rawB, occB = render_cloud(
                IB[k]["R"],
                IB[k]["c"],
                (fxB * sxB, fyB * syB),
                (cxB * sxB, cyB * syB),
                Ww,
                Hw,
                MB["xyz"],
                MB["rgb"],
            )
            iou_a[k], col_a[k] = score_render(rA, rawA, occA, gt_rgb, gt_mask)
            iou_b[k], col_b[k] = score_render(rB, rawB, occB, gt_rgb, gt_mask)

    # 6. Point cloud nearest-neighbour distances
    xyzA = apply_sim3(sim, MA["xyz"]) if len(MA["xyz"]) else MA["xyz"]
    xyzB = MB["xyz"]
    cloud = None
    pa = pb = da = db = None
    if len(xyzA) and len(xyzB):

        def sub(x, m):
            return x if len(x) <= m else x[rng.choice(len(x), m, replace=False)]

        a_s, b_s = sub(xyzA, args.max_points), sub(xyzB, args.max_points)
        scale = float(np.median(np.linalg.norm(xyzB - np.median(xyzB, 0), axis=1)))
        d_b2a = cKDTree(a_s).query(b_s)[0]
        d_a2b = cKDTree(b_s).query(a_s)[0]
        cloud = dict(
            scale=scale,
            b_to_a_med_pct=float(np.median(d_b2a) / scale * 100.0),
            b_to_a_p90_pct=float(np.percentile(d_b2a, 90) / scale * 100.0),
            a_to_b_med_pct=float(np.median(d_a2b) / scale * 100.0),
            a_to_b_p90_pct=float(np.percentile(d_a2b, 90) / scale * 100.0),
        )
        pa, pb = sub(a_s, args.plot_points), sub(b_s, args.plot_points)
        da = cKDTree(b_s).query(pa)[0]
        db = cKDTree(a_s).query(pb)[0]

    # 7. Generate all plots
    print("[Plot] Writing 3D & diagnostic figures ...")
    o = f"outputs/{args.output_dir}"
    frustum_depth = max(
        np.median(np.linalg.norm(cB - cB.mean(0), axis=1)) * args.frustum_scale, 1e-3
    )
    idxA = (
        np.linspace(0, len(xyzA) - 1, min(args.plot_points, len(xyzA)), dtype=int)
        if len(xyzA)
        else []
    )
    idxB = (
        np.linspace(0, len(xyzB) - 1, min(args.plot_points, len(xyzB)), dtype=int)
        if len(xyzB)
        else []
    )
    sA, rA = (xyzA[idxA], MA["rgb"][idxA]) if len(xyzA) else (xyzA, MA["rgb"])
    sB, rB = (xyzB[idxB], MB["rgb"][idxB]) if len(xyzB) else (xyzB, MB["rgb"])
    da_sub = cKDTree(xyzB).query(sA)[0] if (len(sA) and len(xyzB)) else None
    centroid = np.median(xyzB, axis=0) if len(xyzB) else cB.mean(axis=0)

    plot_3d_frustums_and_clouds(
        cA_al,
        cB,
        RA_al,
        RB,
        fa,
        fb,
        aspA,
        aspB,
        sA,
        rA,
        sB,
        rB,
        cGT_in_B,
        RGT_in_B,
        centroid,
        frustum_depth,
        la,
        lb,
        os.path.join(o, "01_3d_frustums_and_clouds.png"),
    )
    plot_3d_error_vectors(
        cA_al,
        cB,
        RA_al,
        RB,
        fa,
        fb,
        aspA,
        aspB,
        frustum_depth,
        rot_err,
        inl,
        names,
        la,
        lb,
        os.path.join(o, "02_3d_pose_error_vectors.png"),
    )
    if cloud is not None:
        plot_cloud_mismatch(
            pa,
            da,
            pb,
            db,
            la,
            lb,
            cloud["scale"],
            os.path.join(o, "03_3d_pointcloud_mismatch.png"),
        )
    plot_hemisphere_map(
        cB,
        centroid,
        splits,
        names,
        rot_err,
        iou_a,
        iou_b,
        os.path.join(o, "04_3d_hemisphere_error_map.png"),
    )
    plot_interactive_3d(
        cA_al,
        cB,
        RA_al,
        RB,
        fa,
        fb,
        aspA,
        aspB,
        sA,
        rA,
        sB,
        rB,
        cGT_in_B,
        RGT_in_B,
        da_sub,
        cloud["scale"] if cloud else None,
        frustum_depth,
        rot_err,
        pos_err,
        med_pr_rot,
        iou_a,
        iou_b,
        inl,
        names,
        splits,
        la,
        lb,
        os.path.join(o, "05_interactive_3d_scene.html"),
    )
    plot_per_image_and_splits(
        names,
        splits,
        rot_err,
        pos_err,
        med_pr_rot,
        med_pr_dir,
        iou_a,
        iou_b,
        la,
        lb,
        args,
        os.path.join(o, "06_per_image_and_splits.png"),
    )
    plot_pair_heatmaps(
        pr_rot, pr_dir, names, os.path.join(o, "07_pairwise_heatmaps.png")
    )
    plot_focal_and_reproj(
        names,
        fa,
        fb,
        repA,
        repB,
        la,
        lb,
        os.path.join(o, "08_focal_and_reprojection.png"),
    )
    if args.images_dir:
        worst_idx = list(np.argsort(-rot_err)[: args.n_render_views])
        plot_render_audit(
            worst_idx,
            pairs,
            IA,
            IB,
            MA,
            MB,
            sim,
            args.work_res,
            args.images_dir,
            args.mask_root,
            rot_err,
            iou_a,
            iou_b,
            col_a,
            col_b,
            la,
            lb,
            os.path.join(o, "09_render_audit_worst_views.png"),
        )

    # 8. Save CSV & JSON summaries
    with open(os.path.join(o, "per_image_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "name",
                "split",
                "ransac_inlier",
                "rot_err_deg",
                "pos_err_pct_radius",
                "med_rel_rot_err_deg",
                "med_dir_err_deg",
                f"iou_{la}",
                f"iou_{lb}",
                f"rgb_l1_{la}",
                f"rgb_l1_{lb}",
                f"gt_rot_err_{la}",
                f"gt_rot_err_{lb}",
                f"f_over_W_{la}",
                f"f_over_W_{lb}",
                "f_ratio_B_over_A",
            ]
        )
        for k in range(n):
            w.writerow(
                [
                    names[k],
                    splits[k],
                    int(inl[k]),
                    f"{rot_err[k]:.4f}",
                    f"{pos_err[k]:.4f}",
                    f"{med_pr_rot[k]:.4f}",
                    f"{med_pr_dir[k]:.4f}",
                    f"{iou_a[k]:.4f}" if np.isfinite(iou_a[k]) else "",
                    f"{iou_b[k]:.4f}" if np.isfinite(iou_b[k]) else "",
                    f"{col_a[k]:.4f}" if np.isfinite(col_a[k]) else "",
                    f"{col_b[k]:.4f}" if np.isfinite(col_b[k]) else "",
                    f"{gt_rot_err_A[k]:.4f}" if np.isfinite(gt_rot_err_A[k]) else "",
                    f"{gt_rot_err_B[k]:.4f}" if np.isfinite(gt_rot_err_B[k]) else "",
                    f"{fa[k]:.5f}",
                    f"{fb[k]:.5f}",
                    f"{f_rel[k]:.4f}",
                ]
            )

    triu = np.triu_indices(n, 1)
    summary = dict(
        label_a=la,
        label_b=lb,
        n_matched=n,
        sim3_scale=s,
        ransac_inliers=int(inl.sum()),
        rot_err_deg=dict(
            mean=float(rot_err.mean()),
            median=float(np.median(rot_err)),
            p90=float(np.percentile(rot_err, 90)),
            max=float(rot_err.max()),
        ),
        pos_err_pct_radius=dict(
            mean=float(pos_err.mean()),
            median=float(np.median(pos_err)),
            max=float(pos_err.max()),
        ),
        pairwise_rel_rot_err_deg=dict(
            median=float(np.nanmedian(pr_rot[triu])),
            p90=float(np.nanpercentile(pr_rot[triu], 90)),
        ),
        render_iou=dict(
            mean_A=float(np.nanmean(iou_a)) if np.isfinite(iou_a).any() else None,
            mean_B=float(np.nanmean(iou_b)) if np.isfinite(iou_b).any() else None,
        ),
        focal=dict(
            n_cameras_A=len({i["cam"] for i in IA}),
            n_cameras_B=len({i["cam"] for i in IB}),
            spread_pct_A=float(fa.std() / max(fa.mean(), 1e-8) * 100.0),
            spread_pct_B=float(fb.std() / max(fb.mean(), 1e-8) * 100.0),
            median_ratio_B_over_A=float(np.median(f_rel)),
        ),
        cloud=cloud,
        worst_images=[names[k] for k in np.argsort(-rot_err)[:8]],
    )
    with open(os.path.join(o, "comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # 9. Console report
    print("\n==================== 3D SPARSE MODEL COMPARISON ====================")
    print(
        f"Models     : {la} vs {lb} | matched={n} | Sim(3) scale={s:.4f} | inliers={int(inl.sum())}/{n}"
    )
    print(
        f"[aligned]  rot err deg : mean={rot_err.mean():.2f} med={np.median(rot_err):.2f} "
        f"p90={np.percentile(rot_err, 90):.2f} max={rot_err.max():.2f}"
    )
    print(
        f"[aligned]  pos err %R  : mean={pos_err.mean():.2f} med={np.median(pos_err):.2f} max={pos_err.max():.2f}"
    )
    print(
        f"[no-align] rel rot deg : med={summary['pairwise_rel_rot_err_deg']['median']:.2f} "
        f"p90={summary['pairwise_rel_rot_err_deg']['p90']:.2f}"
    )
    if np.isfinite(iou_a).any():
        print(
            f"[render]   silhouette IoU : {la} mean={np.nanmean(iou_a):.3f} | {lb} mean={np.nanmean(iou_b):.3f}"
        )
    if cloud:
        print(
            f"[cloud]    {lb}->{la} NN dist: med={cloud['b_to_a_med_pct']:.2f}% p90={cloud['b_to_a_p90_pct']:.2f}% R"
        )
        print(
            f"[cloud]    {la}->{lb} NN dist: med={cloud['a_to_b_med_pct']:.2f}% p90={cloud['a_to_b_p90_pct']:.2f}% R"
        )
    print(f"[worst]    top disagreeing views: {summary['worst_images']}")
    print("====================================================================")
    print(f"Saved outputs to {o}/")


if __name__ == "__main__":
    main()
