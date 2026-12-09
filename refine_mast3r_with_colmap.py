#!/usr/bin/env python3
"""
refine_mast3r_with_colmap.py - Refine MASt3R/DUSt3R poses and focal length using ONLY
COLMAP CLI tools on CPU or GPU, while keeping MASt3R's points3D.bin 100% untouched.

Features:
  - Compatible with COLMAP 3.8 through 3.14+ (inspects --help per flag automatically).
  - Supports both CPU (--cpu / --device cpu) and CUDA GPU (--device auto|gpu).
  - Multi-threaded CPU execution (--num_threads) + --max_image_size / --max_num_features.
  - Preserves MASt3R's original points3D.bin without altering a single 3D point.

Example (CPU-only):
  python refine_mast3r_with_colmap.py \
      --mast3r_sparse /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first/mine_first_master/sparse/0 \
      --images_dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first/mine_first_master/images \
      --output_sparse outputs/master_to_colmap/ \
      --cpu
"""

import argparse
import os
import shutil
import sqlite3
import struct
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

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


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "--mast3r_sparse",
        required=True,
        help="Input MASt3R sparse dir (cameras/images/points3D)",
    )
    p.add_argument(
        "--images_dir",
        required=True,
        help="Root image directory referenced by images.bin",
    )
    p.add_argument(
        "--output_sparse",
        required=True,
        help="Output sparse dir with COLMAP poses/focal + MASt3R cloud",
    )
    p.add_argument("--colmap_bin", default="colmap", help="Path to colmap executable")
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Compute backend: 'auto' (uses CUDA GPU if available, else CPU), 'cpu', or 'gpu'",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU-only execution (shortcut for --device cpu)",
    )
    p.add_argument(
        "--gpu_index",
        default="-1",
        help="CUDA GPU index(es) when using GPU, e.g. '0' or '-1' for auto",
    )
    p.add_argument(
        "--num_threads",
        type=int,
        default=-1,
        help="CPU threads for SIFT/matching/BA (-1 = all available CPU cores)",
    )
    p.add_argument(
        "--max_image_size",
        type=int,
        default=2000,
        help="Max image dimension for SIFT extraction (lower e.g. 1200-1600 speeds up CPU runs)",
    )
    p.add_argument(
        "--max_num_features",
        type=int,
        default=8192,
        help="Max SIFT keypoints per image (lower e.g. 4096 speeds up CPU matching)",
    )
    p.add_argument(
        "--matcher", choices=["exhaustive", "sequential"], default="exhaustive"
    )
    p.add_argument(
        "--single_camera",
        action="store_true",
        default=True,
        help="Share one camera model across all images (default: True)",
    )
    p.add_argument(
        "--multi_camera",
        action="store_false",
        dest="single_camera",
        help="Allow per-image camera intrinsics",
    )
    p.add_argument("--refine_principal_point", action="store_true", default=False)
    p.add_argument("--refine_extra_params", action="store_true", default=False)
    p.add_argument(
        "--ba_iters",
        type=int,
        default=200,
        help="Max bundle adjuster iterations per pass",
    )
    p.add_argument(
        "--work_dir",
        default=None,
        help="Optional persistent directory to keep COLMAP database/logs",
    )
    return p.parse_args()


# ----------------------------------------------------------------------------
# Hardware & Per-Flag COLMAP CLI Capability Detection
# ----------------------------------------------------------------------------
def detect_gpu_available():
    """Returns True if an NVIDIA CUDA GPU is accessible."""
    if shutil.which("nvidia-smi") is not None:
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and b"GPU " in res.stdout:
                return True
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except ImportError:
        pass
    return False


def get_subcommand_help(colmap_bin, subcommand, env):
    try:
        res = subprocess.run(
            [colmap_bin, subcommand, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        return res.stdout
    except Exception:
        return ""


def add_supported_flag(cmd, help_text, value, *candidates):
    """Appends the first matching CLI flag found in `colmap <subcommand> --help`."""
    for flag in candidates:
        if flag in help_text:
            cmd.extend([flag, str(value)])
            return flag
    return None


# ----------------------------------------------------------------------------
# COLMAP Binary/Text I/O Helpers
# ----------------------------------------------------------------------------
def read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAM_NPARAMS[model]
            params = np.array(struct.unpack(f"<{k}d", f.read(8 * k)), np.float64)
            cams[cid] = dict(
                id=int(cid),
                model=int(model),
                width=int(w),
                height=int(h),
                params=params,
            )
    return cams


def read_images_bin(path):
    ims = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", f.read(64))
            name = bytearray()
            while (ch := f.read(1)) != b"\x00":
                name.extend(ch)
            n2 = struct.unpack("<Q", f.read(8))[0]
            f.seek(n2 * 24, os.SEEK_CUR)
            name_str = name.decode().replace("\\", "/")
            R_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            t_w2c = np.array([tx, ty, tz], np.float64)
            c_world = -R_w2c.T @ t_w2c
            ims[name_str] = dict(
                id=int(iid),
                qvec=(qw, qx, qy, qz),
                tvec=(tx, ty, tz),
                cam_id=int(cid),
                name=name_str,
                R_w2c=R_w2c,
                c_world=c_world,
            )
    return ims


def read_cameras_txt(path):
    name_to_id = {v: k for k, v in CAM_NAMES.items()}
    cams = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            t = line.split()
            cid = int(t[0])
            cams[cid] = dict(
                id=cid,
                model=name_to_id[t[1]],
                width=int(t[2]),
                height=int(t[3]),
                params=np.array(t[4:], np.float64),
            )
    return cams


def read_images_txt(path):
    ims = {}
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for i in range(0, len(lines), 2):
        t = lines[i].split()
        iid = int(t[0])
        qw, qx, qy, qz = map(float, t[1:5])
        tx, ty, tz = map(float, t[5:8])
        cid = int(t[8])
        name_str = t[9].replace("\\", "/")
        R_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_w2c = np.array([tx, ty, tz], np.float64)
        ims[name_str] = dict(
            id=iid,
            qvec=(qw, qx, qy, qz),
            tvec=(tx, ty, tz),
            cam_id=cid,
            name=name_str,
            R_w2c=R_w2c,
            c_world=-R_w2c.T @ t_w2c,
        )
    return ims


def load_cameras_and_images(sparse_dir):
    if os.path.exists(os.path.join(sparse_dir, "cameras.bin")):
        return (
            read_cameras_bin(os.path.join(sparse_dir, "cameras.bin")),
            read_images_bin(os.path.join(sparse_dir, "images.bin")),
        )
    if os.path.exists(os.path.join(sparse_dir, "cameras.txt")):
        return (
            read_cameras_txt(os.path.join(sparse_dir, "cameras.txt")),
            read_images_txt(os.path.join(sparse_dir, "images.txt")),
        )
    raise SystemExit(f"No cameras.bin or cameras.txt found in {sparse_dir}")


def write_cameras_bin(path, cams):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid in sorted(cams):
            c = cams[cid]
            f.write(struct.pack("<IiQQ", c["id"], c["model"], c["width"], c["height"]))
            f.write(struct.pack(f"<{len(c['params'])}d", *c["params"]))


def write_images_bin_empty_tracks(path, ims_list):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(ims_list)))
        for im in ims_list:
            qw, qx, qy, qz = im["qvec"]
            tx, ty, tz = im["tvec"]
            f.write(
                struct.pack(
                    "<I4d3dI", im["id"], qw, qx, qy, qz, tx, ty, tz, im["cam_id"]
                )
            )
            f.write(im["name"].encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def write_empty_points3d_bin(path):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 0))


# ----------------------------------------------------------------------------
# Subprocess & Database Sync
# ----------------------------------------------------------------------------
def run_cmd(cmd, env):
    print(f"\n[COLMAP] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


def sync_db_and_init_sparse(db_path, mast3r_cams, mast3r_ims, init_sparse_dir):
    """
    Syncs COLMAP database.db camera parameters and image_ids with MASt3R's initial
    poses and intrinsics so point_triangulator starts from exact MASt3R geometry.
    """
    os.makedirs(init_sparse_dir, exist_ok=True)
    by_base = {os.path.basename(k): v for k, v in mast3r_ims.items()}

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    db_images = cur.execute("SELECT image_id, camera_id, name FROM images").fetchall()
    if not db_images:
        raise SystemExit("COLMAP feature_extractor found 0 images in --images_dir.")

    img_cols = {row[1] for row in cur.execute("PRAGMA table_info(images)").fetchall()}
    has_prior_cols = {"prior_qw", "prior_tx"}.issubset(img_cols)

    synced_cams = {}
    synced_ims = []

    for db_iid, db_cid, db_name in db_images:
        norm_name = db_name.replace("\\", "/")
        m_im = mast3r_ims.get(norm_name) or by_base.get(os.path.basename(norm_name))
        if m_im is None:
            print(
                f"[Warn] Image '{db_name}' in images_dir not found in MASt3R images; skipping."
            )
            continue

        m_cam = mast3r_cams[m_im["cam_id"]]
        if db_cid not in synced_cams:
            synced_cams[db_cid] = dict(
                id=int(db_cid),
                model=int(m_cam["model"]),
                width=int(m_cam["width"]),
                height=int(m_cam["height"]),
                params=m_cam["params"].copy(),
            )
            cur.execute(
                "UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                (
                    int(m_cam["model"]),
                    int(m_cam["width"]),
                    int(m_cam["height"]),
                    m_cam["params"].tobytes(),
                    int(db_cid),
                ),
            )

        qw, qx, qy, qz = m_im["qvec"]
        tx, ty, tz = m_im["tvec"]
        if has_prior_cols:
            cur.execute(
                """UPDATE images
                   SET prior_qw=?, prior_qx=?, prior_qy=?, prior_qz=?, prior_tx=?, prior_ty=?, prior_tz=?
                   WHERE image_id=?""",
                (qw, qx, qy, qz, tx, ty, tz, int(db_iid)),
            )

        synced_ims.append(
            dict(
                id=int(db_iid),
                qvec=(qw, qx, qy, qz),
                tvec=(tx, ty, tz),
                cam_id=int(db_cid),
                name=db_name,
                c_world=m_im["c_world"],
            )
        )

    conn.commit()
    conn.close()

    if len(synced_ims) < 3:
        raise SystemExit(
            f"Only {len(synced_ims)} matched images between database.db and MASt3R sparse model."
        )

    write_cameras_bin(os.path.join(init_sparse_dir, "cameras.bin"), synced_cams)
    write_images_bin_empty_tracks(
        os.path.join(init_sparse_dir, "images.bin"), synced_ims
    )
    write_empty_points3d_bin(os.path.join(init_sparse_dir, "points3D.bin"))
    print(
        f"[Sync] Synced {len(synced_ims)} images and {len(synced_cams)} camera(s) into {init_sparse_dir}"
    )
    return synced_ims


# ----------------------------------------------------------------------------
# Main COLMAP Pipeline (CPU & GPU, COLMAP 3.8 -> 3.14+)
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    mast3r_sparse = os.path.abspath(args.mast3r_sparse)
    images_dir = os.path.abspath(args.images_dir)
    output_sparse = os.path.abspath(args.output_sparse)

    pts_bin_src = os.path.join(mast3r_sparse, "points3D.bin")
    pts_txt_src = os.path.join(mast3r_sparse, "points3D.txt")
    if not os.path.exists(pts_bin_src) and not os.path.exists(pts_txt_src):
        raise SystemExit(f"Missing points3D.bin / points3D.txt in {mast3r_sparse}")

    mode = "cpu" if args.cpu else args.device
    use_gpu = detect_gpu_available() if mode == "auto" else (mode == "gpu")
    n_threads = args.num_threads if args.num_threads > 0 else (os.cpu_count() or 4)
    gpu_flag = "1" if use_gpu else "0"

    env = os.environ.copy()
    if os.name != "nt":
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["OMP_NUM_THREADS"] = str(n_threads)

    matcher_bin = (
        "exhaustive_matcher" if args.matcher == "exhaustive" else "sequential_matcher"
    )
    help_ext = get_subcommand_help(args.colmap_bin, "feature_extractor", env)
    help_mat = get_subcommand_help(args.colmap_bin, matcher_bin, env)
    help_tri = get_subcommand_help(args.colmap_bin, "point_triangulator", env)
    help_ba = get_subcommand_help(args.colmap_bin, "bundle_adjuster", env)
    help_aln = get_subcommand_help(args.colmap_bin, "model_aligner", env)

    print(f"[Backend] mode={'GPU (CUDA)' if use_gpu else 'CPU'} | threads={n_threads}")

    mast3r_cams, mast3r_ims = load_cameras_and_images(mast3r_sparse)
    cam0 = next(iter(mast3r_cams.values()))
    cam_model_name = CAM_NAMES[cam0["model"]]

    cleanup_work = args.work_dir is None
    work_dir = (
        os.path.abspath(args.work_dir)
        if args.work_dir
        else tempfile.mkdtemp(prefix="colmap_refine_")
    )
    os.makedirs(work_dir, exist_ok=True)

    try:
        db_path = os.path.join(work_dir, "database.db")
        init_sparse = os.path.join(work_dir, "01_init_sparse")
        tri_pass1 = os.path.join(work_dir, "02_triangulated_p1")
        ba_pass1 = os.path.join(work_dir, "03_ba_refined_p1")
        tri_pass2 = os.path.join(work_dir, "04_triangulated_p2")
        ba_pass2 = os.path.join(work_dir, "05_ba_refined_p2")
        ba_aligned = os.path.join(work_dir, "06_ba_aligned")
        for d in (tri_pass1, ba_pass1, tri_pass2, ba_pass2, ba_aligned):
            os.makedirs(d, exist_ok=True)

        # 1. Extract SIFT features (resolving exact flag names from --help)
        ext_cmd = [
            args.colmap_bin,
            "feature_extractor",
            "--database_path",
            db_path,
            "--image_path",
            images_dir,
            "--ImageReader.camera_model",
            cam_model_name,
            "--ImageReader.single_camera",
            "1" if args.single_camera else "0",
        ]
        add_supported_flag(
            ext_cmd,
            help_ext,
            gpu_flag,
            "--FeatureExtraction.use_gpu",
            "--SiftExtraction.use_gpu",
        )
        add_supported_flag(
            ext_cmd,
            help_ext,
            n_threads,
            "--FeatureExtraction.num_threads",
            "--SiftExtraction.num_threads",
        )
        add_supported_flag(
            ext_cmd,
            help_ext,
            args.max_image_size,
            "--SiftExtraction.max_image_size",
            "--FeatureExtraction.max_image_size",
        )
        add_supported_flag(
            ext_cmd,
            help_ext,
            args.max_num_features,
            "--SiftExtraction.max_num_features",
            "--FeatureExtraction.max_num_features",
        )
        if use_gpu:
            add_supported_flag(
                ext_cmd,
                help_ext,
                args.gpu_index,
                "--FeatureExtraction.gpu_index",
                "--SiftExtraction.gpu_index",
            )
        run_cmd(ext_cmd, env)

        # 2. Inject MASt3R intrinsics & initial poses into database.db + init_sparse
        synced_ims = sync_db_and_init_sparse(
            db_path, mast3r_cams, mast3r_ims, init_sparse
        )

        # 3. Feature matching
        mat_cmd = [
            args.colmap_bin,
            matcher_bin,
            "--database_path",
            db_path,
        ]
        add_supported_flag(
            mat_cmd,
            help_mat,
            gpu_flag,
            "--FeatureMatching.use_gpu",
            "--SiftMatching.use_gpu",
        )
        add_supported_flag(
            mat_cmd,
            help_mat,
            n_threads,
            "--FeatureMatching.num_threads",
            "--SiftMatching.num_threads",
        )
        add_supported_flag(
            mat_cmd,
            help_mat,
            "1",
            "--FeatureMatching.guided_matching",
            "--SiftMatching.guided_matching",
        )
        if use_gpu:
            add_supported_flag(
                mat_cmd,
                help_mat,
                args.gpu_index,
                "--FeatureMatching.gpu_index",
                "--SiftMatching.gpu_index",
            )
        run_cmd(mat_cmd, env)

        # 4. Pass 1: Triangulate SIFT tracks from MASt3R poses + Bundle Adjust focal & poses
        tri_cmd_1 = [
            args.colmap_bin,
            "point_triangulator",
            "--database_path",
            db_path,
            "--image_path",
            images_dir,
            "--input_path",
            init_sparse,
            "--output_path",
            tri_pass1,
        ]
        add_supported_flag(
            tri_cmd_1, help_tri, "0", "--Mapper.tri_ignore_two_view_tracks"
        )
        run_cmd(tri_cmd_1, env)

        ba_flags = []
        add_supported_flag(
            ba_flags, help_ba, "1", "--BundleAdjustment.refine_focal_length"
        )
        add_supported_flag(
            ba_flags,
            help_ba,
            "1" if args.refine_principal_point else "0",
            "--BundleAdjustment.refine_principal_point",
        )
        add_supported_flag(
            ba_flags,
            help_ba,
            "1" if args.refine_extra_params else "0",
            "--BundleAdjustment.refine_extra_params",
        )
        add_supported_flag(
            ba_flags, help_ba, "1", "--BundleAdjustment.refine_extrinsics"
        )
        add_supported_flag(
            ba_flags, help_ba, args.ba_iters, "--BundleAdjustment.max_num_iterations"
        )

        run_cmd(
            [
                args.colmap_bin,
                "bundle_adjuster",
                "--input_path",
                tri_pass1,
                "--output_path",
                ba_pass1,
                *ba_flags,
            ],
            env,
        )

        # 5. Pass 2: Re-triangulate with updated focal length + final Bundle Adjustment
        tri_cmd_2 = [
            args.colmap_bin,
            "point_triangulator",
            "--database_path",
            db_path,
            "--image_path",
            images_dir,
            "--input_path",
            ba_pass1,
            "--output_path",
            tri_pass2,
        ]
        add_supported_flag(
            tri_cmd_2, help_tri, "0", "--Mapper.tri_ignore_two_view_tracks"
        )
        run_cmd(tri_cmd_2, env)

        run_cmd(
            [
                args.colmap_bin,
                "bundle_adjuster",
                "--input_path",
                tri_pass2,
                "--output_path",
                ba_pass2,
                *ba_flags,
            ],
            env,
        )

        # 6. Align COLMAP-refined poses back to MASt3R's exact world frame via colmap model_aligner
        ref_txt = os.path.join(work_dir, "mast3r_ref_centers.txt")
        centers = []
        with open(ref_txt, "w") as f:
            for im in synced_ims:
                cx, cy, cz = im["c_world"]
                f.write(f"{im['name']} {cx:.10f} {cy:.10f} {cz:.10f}\n")
                centers.append(im["c_world"])
        centers = np.asarray(centers)  # shape: (N_cameras, 3)
        scene_radius = float(
            np.median(np.linalg.norm(centers - centers.mean(axis=0), axis=1))
        )
        max_align_err = max(0.15 * scene_radius, 1e-3)

        aln_cmd = [
            args.colmap_bin,
            "model_aligner",
            "--input_path",
            ba_pass2,
            "--output_path",
            ba_aligned,
            "--ref_images_path",
            ref_txt,
        ]
        add_supported_flag(aln_cmd, help_aln, "0", "--ref_is_gps")
        add_supported_flag(aln_cmd, help_aln, "custom", "--alignment_type")
        add_supported_flag(
            aln_cmd,
            help_aln,
            f"{max_align_err:.6f}",
            "--alignment_max_error",
            "--max_error",
        )
        run_cmd(aln_cmd, env)

        # 7. Assemble final output: COLMAP cameras.bin + images.bin + untouched MASt3R points3D.bin
        os.makedirs(output_sparse, exist_ok=True)
        shutil.copy2(
            os.path.join(ba_aligned, "cameras.bin"),
            os.path.join(output_sparse, "cameras.bin"),
        )
        shutil.copy2(
            os.path.join(ba_aligned, "images.bin"),
            os.path.join(output_sparse, "images.bin"),
        )

        if os.path.exists(pts_bin_src):
            shutil.copy2(pts_bin_src, os.path.join(output_sparse, "points3D.bin"))
        else:
            tmp_pts_dir = os.path.join(work_dir, "07_pts_conv")
            os.makedirs(tmp_pts_dir, exist_ok=True)
            shutil.copy2(
                os.path.join(ba_aligned, "cameras.bin"),
                os.path.join(tmp_pts_dir, "cameras.bin"),
            )
            shutil.copy2(
                os.path.join(ba_aligned, "images.bin"),
                os.path.join(tmp_pts_dir, "images.bin"),
            )
            shutil.copy2(pts_txt_src, os.path.join(tmp_pts_dir, "points3D.txt"))
            run_cmd(
                [
                    args.colmap_bin,
                    "model_converter",
                    "--input_path",
                    tmp_pts_dir,
                    "--output_path",
                    output_sparse,
                    "--output_type",
                    "BIN",
                ],
                env,
            )

        # 8. Report before vs. after focal length & pose deltas
        refined_cams = read_cameras_bin(os.path.join(output_sparse, "cameras.bin"))
        refined_ims = read_images_bin(os.path.join(output_sparse, "images.bin"))
        rcam0 = next(iter(refined_cams.values()))

        rot_deltas, pos_deltas = [], []
        for name, r_im in refined_ims.items():
            m_im = mast3r_ims.get(name)
            if m_im is None:
                continue
            d_ang = np.degrees(
                np.arccos(
                    np.clip(
                        (np.trace(m_im["R_w2c"].T @ r_im["R_w2c"]) - 1.0) / 2.0,
                        -1.0,
                        1.0,
                    )
                )
            )
            d_pos = (
                np.linalg.norm(m_im["c_world"] - r_im["c_world"])
                / max(scene_radius, 1e-8)
                * 100.0
            )
            rot_deltas.append(d_ang)
            pos_deltas.append(d_pos)

        print("\n================ COLMAP REFINEMENT SUMMARY ================")
        print(
            f"Backend          : {'GPU (CUDA)' if use_gpu else f'CPU ({n_threads} threads)'}"
        )
        print(
            f"Focal length (px): MASt3R={cam0['params'][0]:.2f} -> COLMAP-refined={rcam0['params'][0]:.2f}"
        )
        if rot_deltas:
            print(
                f"Pose adjustment  : rot median={np.median(rot_deltas):.2f}° (max={np.max(rot_deltas):.2f}°) | "
                f"pos median={np.median(pos_deltas):.2f}% R"
            )
        print("Point cloud      : Original MASt3R points3D preserved untouched")
        print(f"Output saved to  : {output_sparse}/")
        print("===========================================================")

    finally:
        if cleanup_work and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
