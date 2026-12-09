#!/usr/bin/env python3
"""
triangulate_from_colmap_poses.py - Build a NEW point cloud from an existing COLMAP
sparse model, keeping its camera poses and intrinsics FIXED.

Pipeline (only COLMAP CLI tools, CPU or GPU, COLMAP 3.8 -> 3.14+):
  1. feature_extractor  : SIFT on --images_dir
  2. inject the existing cameras + poses into database.db / an init sparse model
  3. matcher            : exhaustive or sequential
  4. point_triangulator : triangulate tracks with poses/intrinsics frozen
  5. (optional) export PLY, report max pose change vs. the input model

The old points3D is ignored. The output has the same cameras/poses and a fresh points3D.

Example:
  python triangulate_from_colmap_poses.py \
      --sparse /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first/mine_first_gt/sparse/0 \
      --images_dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first/mine_first_rgb_2 \
      --output_sparse outputs/new_cloud/ \
      --cpu --export_ply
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
    0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL",
    4: "OPENCV", 5: "OPENCV_FISHEYE", 6: "FULL_OPENCV", 7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE", 9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sparse", required=True, help="Existing COLMAP sparse dir (cameras/images, .bin or .txt)")
    p.add_argument("--images_dir", required=True, help="Root image directory")
    p.add_argument("--output_sparse", required=True, help="Output dir (cameras.bin, images.bin, points3D.bin)")
    p.add_argument("--colmap_bin", default="colmap")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--cpu", action="store_true", help="Shortcut for --device cpu")
    p.add_argument("--gpu_index", default="-1")
    p.add_argument("--num_threads", type=int, default=-1)
    p.add_argument("--max_image_size", type=int, default=2000)
    p.add_argument("--max_num_features", type=int, default=8192)
    p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive")
    p.add_argument("--min_tri_angle", type=float, default=1.5,
                   help="Min triangulation angle in degrees (higher = cleaner, fewer points)")
    p.add_argument("--max_reproj_error", type=float, default=4.0,
                   help="Max reprojection error in px for kept points")
    p.add_argument("--min_track_len", type=int, default=2,
                   help="Drop points seen in fewer images than this (post-filter)")
    p.add_argument("--keep_two_view_tracks", action="store_true", default=True)
    p.add_argument("--export_ply", action="store_true", help="Also write points3D.ply")
    p.add_argument("--work_dir", default=None, help="Persistent dir for database/logs")
    p.add_argument("--reuse_db", action="store_true",
                   help="If work_dir/database.db exists, skip extraction+matching")
    return p.parse_args()


# ------------------------------ helpers ------------------------------------
def detect_gpu_available():
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=5, check=False)
            if r.returncode == 0 and b"GPU " in r.stdout:
                return True
        except Exception:
            pass
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def get_help(colmap_bin, sub, env):
    try:
        r = subprocess.run([colmap_bin, sub, "--help"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, env=env, timeout=10, check=False)
        return r.stdout
    except Exception:
        return ""


def add_flag(cmd, help_text, value, *candidates):
    """Append the first flag in `candidates` that this COLMAP version supports."""
    for flag in candidates:
        if flag in help_text:
            cmd.extend([flag, str(value)])
            return flag
    return None


def run_cmd(cmd, env):
    print(f"\n[COLMAP] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


# ------------------------------ model I/O ----------------------------------
def read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAM_NPARAMS[model]
            params = np.array(struct.unpack(f"<{k}d", f.read(8 * k)), np.float64)
            cams[cid] = dict(id=int(cid), model=int(model), width=int(w), height=int(h), params=params)
    return cams


def _pack_image(iid, q, t, cid, name, R=None):
    R_w2c = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return dict(id=int(iid), qvec=tuple(q), tvec=tuple(t), cam_id=int(cid), name=name,
                R_w2c=R_w2c, c_world=-R_w2c.T @ np.asarray(t, np.float64))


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
            nm = name.decode().replace("\\", "/")
            ims[nm] = _pack_image(iid, (qw, qx, qy, qz), (tx, ty, tz), cid, nm)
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
            cams[int(t[0])] = dict(id=int(t[0]), model=name_to_id[t[1]], width=int(t[2]),
                                   height=int(t[3]), params=np.array(t[4:], np.float64))
    return cams


def read_images_txt(path):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    ims = {}
    for i in range(0, len(lines), 2):
        t = lines[i].split()
        nm = t[9].replace("\\", "/")
        ims[nm] = _pack_image(int(t[0]), tuple(map(float, t[1:5])), tuple(map(float, t[5:8])),
                              int(t[8]), nm)
    return ims


def load_model(d):
    if os.path.exists(os.path.join(d, "cameras.bin")):
        return read_cameras_bin(os.path.join(d, "cameras.bin")), read_images_bin(os.path.join(d, "images.bin"))
    if os.path.exists(os.path.join(d, "cameras.txt")):
        return read_cameras_txt(os.path.join(d, "cameras.txt")), read_images_txt(os.path.join(d, "images.txt"))
    raise SystemExit(f"No cameras.bin / cameras.txt in {d}")


def write_cameras_bin(path, cams):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid in sorted(cams):
            c = cams[cid]
            f.write(struct.pack("<IiQQ", c["id"], c["model"], c["width"], c["height"]))
            f.write(struct.pack(f"<{len(c['params'])}d", *c["params"]))


def write_images_bin_empty(path, ims):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(ims)))
        for im in ims:
            f.write(struct.pack("<I4d3dI", im["id"], *im["qvec"], *im["tvec"], im["cam_id"]))
            f.write(im["name"].encode() + b"\x00")
            f.write(struct.pack("<Q", 0))


# --------------------------- DB sync / init model ---------------------------
def sync_db_and_init_sparse(db_path, cams, ims, init_dir):
    """Write the existing cameras into database.db and create an init model
    (existing poses, zero points) using the database's image/camera ids."""
    os.makedirs(init_dir, exist_ok=True)
    by_base = {os.path.basename(k): v for k, v in ims.items()}

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    db_images = cur.execute("SELECT image_id, camera_id, name FROM images").fetchall()
    if not db_images:
        raise SystemExit("Database has 0 images; check --images_dir.")

    synced_cams, synced_ims = {}, []
    for db_iid, db_cid, db_name in db_images:
        nm = db_name.replace("\\", "/")
        im = ims.get(nm) or by_base.get(os.path.basename(nm))
        if im is None:
            print(f"[Warn] '{db_name}' not in input sparse model; skipping.")
            continue
        cam = cams[im["cam_id"]]
        if db_cid not in synced_cams:
            synced_cams[db_cid] = dict(id=int(db_cid), model=int(cam["model"]), width=int(cam["width"]),
                                       height=int(cam["height"]), params=cam["params"].copy())
            cur.execute("UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 "
                        "WHERE camera_id=?",
                        (int(cam["model"]), int(cam["width"]), int(cam["height"]),
                         cam["params"].astype(np.float64).tobytes(), int(db_cid)))
        synced_ims.append(dict(id=int(db_iid), qvec=im["qvec"], tvec=im["tvec"],
                               cam_id=int(db_cid), name=db_name))
    conn.commit()
    conn.close()

    if len(synced_ims) < 2:
        raise SystemExit(f"Only {len(synced_ims)} images matched between database and sparse model.")

    write_cameras_bin(os.path.join(init_dir, "cameras.bin"), synced_cams)
    write_images_bin_empty(os.path.join(init_dir, "images.bin"), synced_ims)
    with open(os.path.join(init_dir, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", 0))
    print(f"[Sync] {len(synced_ims)} images / {len(synced_cams)} camera(s) -> {init_dir}")
    return synced_ims


# ------------------------------- main ---------------------------------------
def main():
    a = parse_args()
    sparse = os.path.abspath(a.sparse)
    images_dir = os.path.abspath(a.images_dir)
    out_dir = os.path.abspath(a.output_sparse)

    mode = "cpu" if a.cpu else a.device
    use_gpu = detect_gpu_available() if mode == "auto" else (mode == "gpu")
    n_threads = a.num_threads if a.num_threads > 0 else (os.cpu_count() or 4)
    gpu_flag = "1" if use_gpu else "0"

    env = os.environ.copy()
    if os.name != "nt":
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["OMP_NUM_THREADS"] = str(n_threads)

    matcher_bin = "exhaustive_matcher" if a.matcher == "exhaustive" else "sequential_matcher"
    h_ext = get_help(a.colmap_bin, "feature_extractor", env)
    h_mat = get_help(a.colmap_bin, matcher_bin, env)
    h_tri = get_help(a.colmap_bin, "point_triangulator", env)
    h_flt = get_help(a.colmap_bin, "point_filtering", env)
    print(f"[Backend] {'GPU (CUDA)' if use_gpu else 'CPU'} | threads={n_threads}")

    cams, ims = load_model(sparse)
    single_camera = len(cams) == 1
    cam_model_name = CAM_NAMES[next(iter(cams.values()))["model"]]

    cleanup = a.work_dir is None
    work = os.path.abspath(a.work_dir) if a.work_dir else tempfile.mkdtemp(prefix="colmap_tri_")
    os.makedirs(work, exist_ok=True)

    try:
        db_path = os.path.join(work, "database.db")
        init_dir = os.path.join(work, "01_init_sparse")
        tri_dir = os.path.join(work, "02_triangulated")
        os.makedirs(tri_dir, exist_ok=True)
        have_db = a.reuse_db and os.path.exists(db_path)

        # 1. Features
        if not have_db:
            cmd = [a.colmap_bin, "feature_extractor", "--database_path", db_path,
                   "--image_path", images_dir,
                   "--ImageReader.camera_model", cam_model_name,
                   "--ImageReader.single_camera", "1" if single_camera else "0"]
            add_flag(cmd, h_ext, gpu_flag, "--FeatureExtraction.use_gpu", "--SiftExtraction.use_gpu")
            add_flag(cmd, h_ext, n_threads, "--FeatureExtraction.num_threads", "--SiftExtraction.num_threads")
            add_flag(cmd, h_ext, a.max_image_size, "--SiftExtraction.max_image_size",
                     "--FeatureExtraction.max_image_size")
            add_flag(cmd, h_ext, a.max_num_features, "--SiftExtraction.max_num_features",
                     "--FeatureExtraction.max_num_features")
            if use_gpu:
                add_flag(cmd, h_ext, a.gpu_index, "--FeatureExtraction.gpu_index", "--SiftExtraction.gpu_index")
            run_cmd(cmd, env)

        # 2. Inject existing cameras/poses
        synced = sync_db_and_init_sparse(db_path, cams, ims, init_dir)

        # 3. Matching
        if not have_db:
            cmd = [a.colmap_bin, matcher_bin, "--database_path", db_path]
            add_flag(cmd, h_mat, gpu_flag, "--FeatureMatching.use_gpu", "--SiftMatching.use_gpu")
            add_flag(cmd, h_mat, n_threads, "--FeatureMatching.num_threads", "--SiftMatching.num_threads")
            if use_gpu:
                add_flag(cmd, h_mat, a.gpu_index, "--FeatureMatching.gpu_index", "--SiftMatching.gpu_index")
            run_cmd(cmd, env)

        # 4. Triangulate with everything frozen
        cmd = [a.colmap_bin, "point_triangulator", "--database_path", db_path,
               "--image_path", images_dir, "--input_path", init_dir, "--output_path", tri_dir]
        add_flag(cmd, h_tri, "0" if a.keep_two_view_tracks else "1", "--Mapper.tri_ignore_two_view_tracks")
        add_flag(cmd, h_tri, a.min_tri_angle, "--Mapper.tri_min_angle")
        add_flag(cmd, h_tri, a.max_reproj_error, "--Mapper.filter_max_reproj_error")
        add_flag(cmd, h_tri, a.min_tri_angle, "--Mapper.filter_min_tri_angle")
        # keep intrinsics and poses fixed during the triangulator's internal BA
        add_flag(cmd, h_tri, "0", "--Mapper.ba_refine_focal_length")
        add_flag(cmd, h_tri, "0", "--Mapper.ba_refine_principal_point")
        add_flag(cmd, h_tri, "0", "--Mapper.ba_refine_extra_params")
        if not add_flag(cmd, h_tri, "1", "--Mapper.fix_existing_frames", "--Mapper.fix_existing_images"):
            print("[Warn] No fix_existing_* flag found; poses are verified after triangulation.")
        add_flag(cmd, h_tri, n_threads, "--Mapper.num_threads")
        run_cmd(cmd, env)

        # 5. Optional track-length filter
        final_dir = tri_dir
        if a.min_track_len > 2 and h_flt:
            filt = os.path.join(work, "03_filtered")
            os.makedirs(filt, exist_ok=True)
            cmd = [a.colmap_bin, "point_filtering", "--input_path", tri_dir, "--output_path", filt]
            if add_flag(cmd, h_flt, a.min_track_len, "--min_track_len"):
                run_cmd(cmd, env)
                final_dir = filt

        # 6. Output
        os.makedirs(out_dir, exist_ok=True)
        for fn in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.copy2(os.path.join(final_dir, fn), os.path.join(out_dir, fn))

        if a.export_ply:
            run_cmd([a.colmap_bin, "model_converter", "--input_path", out_dir,
                     "--output_path", os.path.join(out_dir, "points3D.ply"),
                     "--output_type", "PLY"], env)

        # 7. Report
        with open(os.path.join(out_dir, "points3D.bin"), "rb") as f:
            n_pts = struct.unpack("<Q", f.read(8))[0]
        new_ims = read_images_bin(os.path.join(out_dir, "images.bin"))
        by_base = {os.path.basename(k): v for k, v in ims.items()}
        max_ang, max_pos = 0.0, 0.0
        for nm, n_im in new_ims.items():
            o = ims.get(nm) or by_base.get(os.path.basename(nm))
            if o is None:
                continue
            c = (np.trace(o["R_w2c"].T @ n_im["R_w2c"]) - 1.0) / 2.0
            max_ang = max(max_ang, float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
            max_pos = max(max_pos, float(np.linalg.norm(o["c_world"] - n_im["c_world"])))

        print("\n================ TRIANGULATION SUMMARY ================")
        print(f"Backend        : {'GPU (CUDA)' if use_gpu else f'CPU ({n_threads} threads)'}")
        print(f"Images         : {len(new_ims)}  (input model: {len(ims)})")
        print(f"New 3D points  : {n_pts}")
        print(f"Pose drift     : max rot={max_ang:.6f} deg | max center shift={max_pos:.3e} (scene units)")
        print(f"Output         : {out_dir}/")
        print("=======================================================")
    finally:
        if cleanup and os.path.exists(work):
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()