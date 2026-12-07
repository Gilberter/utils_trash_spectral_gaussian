import argparse
import os

import numpy as np

from utils import (
    diagnose_high_intensity,
    exr_sample_to_cube_real,
    histogram_intensity,
    log_normalization,
    normalize_per_image,
    save_cube_npy,
    save_rgb,
    snv_transformation,
    stream_view_names_real,
)
from utils_color import spectrum_to_rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root-dir", type=str, default="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA"
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="david",
        choices=["david", "scene-2", "scene-3", "scene-4"],
    )
    parser.add_argument("--save-dir-output", type=str)
    parser.add_argument("--save-dir-npy", type=str)
    parser.add_argument("--save-dir-rgb", type=str)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument(
        "--norm",
        type=str,
        default="min-max",
        choices=["min-max", "log", "clamp", "svn", "raw"],
    )

    parser.add_argument("--run-diag", action="store_true")
    parser.add_argument("--save-npy", action="store_true")
    parser.add_argument("--save-rgb", action="store_true")
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help=(
            "Save each assembled EXR cube directly as NPY, without normalization, "
            "clipping, diagnostics, or RGB conversion."
        ),
    )
    parser.add_argument("--use-scene-root", action="store_true")
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--use-percentile", type=float, default=0.0)
    parser.add_argument("--optimize", action="store_true")

    args = parser.parse_args()

    scene_root = f"{args.root_dir}/{args.scene}"
    extracted_path = f"{scene_root}/{args.scene}_extracted/exr"
    mask_path = f"{scene_root}/{args.scene}_mask"
    if not args.save_dir_npy:
        save_npy_new = f"{scene_root}/{args.scene}_npy"
    else:
        save_npy_new = f"{scene_root}/{args.save_dir_npy}"
    if args.save_npy or args.raw_only:
        os.makedirs(save_npy_new, exist_ok=True)

    if not args.save_dir_rgb:  # rgb save
        save_rgb_new = f"{scene_root}/{args.scene}_rgb"
    else:
        save_rgb_new = f"{scene_root}/{args.save_dir_rgb}"
    if args.save_rgb and not args.raw_only:
        os.makedirs(save_rgb_new, exist_ok=True)

    test_path_image = f"{args.root_dir}/test/{args.scene}"

    # 1. Quickly find file names without touching the disk for pixel contents
    view_names = stream_view_names_real(extracted_path, args.samples)

    for idx, view_name in enumerate(view_names):
        print(
            f" -> Loading & Processing view: {view_name} ({idx + 1}/{len(view_names)})",
            end="\r",
        )
        view_folder_path = f"{extracted_path}/{view_name}"
        # 2. Lazy Load: Only read the specific file we are currently working on
        cube = exr_sample_to_cube_real(view_folder_path)

        if args.raw_only:
            raw_path = os.path.join(save_npy_new, f"{view_name}.npy")
            np.save(raw_path, cube)
            print(
                f"Saving raw cube {raw_path} -> {cube.shape} "
                f"min={cube.min():.4f} max={cube.max():.4f}"
            )
            del cube
            continue

        # 3. Apply Normalization Inline
        if args.norm == "raw":
            cube_norm = cube
        elif args.norm == "log":
            cube_norm = log_normalization(cube)
        elif args.norm == "min-max":
            cube_norm = normalize_per_image(cube, args.use_percentile)
        elif args.norm == "clamp":
            cube_norm = np.clip(cube, 0.0, 1.0)
        elif args.norm == "svn":
            cube_norm = snv_transformation(cube)

        if args.run_diag:
            test_save_path_image = f"{test_path_image}/{view_name}_{args.norm}"
            histogram_intensity(cube, test_save_path_image, view_name)
            diagnose_high_intensity(
                cube,
                test_save_path_image,
                view_name,
                np.percentile(cube, 99.95),
            )
            histogram_intensity(cube_norm, f"{test_save_path_image}_norm", view_name)
            diagnose_high_intensity(
                cube_norm,
                f"{test_save_path_image}_norm",
                view_name,
                np.percentile(cube_norm, 99.95),
            )

        if args.save_rgb:
            cube_rgb = spectrum_to_rgb(cube_norm)
            save_rgb(cube_rgb, f"{save_rgb_new}", view_name)

        if args.save_npy:
            if args.norm == "raw":
                raw_path = os.path.join(save_npy_new, f"{view_name}.npy")
                np.save(raw_path, cube_norm)
                print(
                    f"Saving raw cube {raw_path} -> {cube_norm.shape} "
                    f"min={cube_norm.min():.4f} max={cube_norm.max():.4f}"
                )
            else:
                save_cube_npy(cube_norm, f"{save_npy_new}", view_name)

        del cube, cube_norm

    if args.save_npy and not args.raw_only:
        info_file_path = f"{save_npy_new}/info.txt"
        with open(info_file_path, "w") as f:
            f.write(f"Normalization method used: {args.norm}\n")
            f.write(f"Target scene: {args.scene}\n")
            f.write(f"Use percentile flag: {args.use_percentile}\n")


if __name__ == "__main__":
    main()
    # python python load_synthetic.py --scene ajar --run-diag --save-dir-output test --norm min-max --samples 2
    # Ajar Min Max Raw Normalization an save it in ajar_npy_3
    # python load_real.py --scene david --norm min-max --save-dir-npy david_npy --save-npy
    # python load_real.py --scene david --raw-only --save-dir-npy david_raw
