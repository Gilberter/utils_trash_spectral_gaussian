import argparse
import os

import numpy as np

from utils import (
    diagnostic_compare_normalizations,
    histogram_intensity,
    load_mask,
    load_synthetic_dataset,
    log_normalization,
    min_max_normalization,
    save_cube_npy,
    save_rgb,
    snv_transformation,
)
from utils_color import spectrum_to_rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=str, default="/disk/SYNTHETIC_NESPOF_DATA")
    parser.add_argument(
        "--scene",
        type=str,
        default="hotdog",
        choices=["hotdog", "ajar", "cbox_sphere", "cbox_dragon"],
    )
    parser.add_argument(
        "--save-dir-output",
        type=str,
        default="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/test",
    )
    parser.add_argument("--save-dir-npy", type=str)
    parser.add_argument("--save-dir-rgb", type=str)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument(
        "--norm",
        type=str,
        default="min-max",
        choices=["min-max", "log", "clamp", "svn"],
    )

    parser.add_argument("--run-diag", action="store_true")
    parser.add_argument("--save-npy", action="store_true")
    parser.add_argument("--save-rgb", action="store_true")
    parser.add_argument("--use-scene-root", action="store_true")
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--use-percentile", type=float, default=0.0)
    parser.add_argument("--optimize", action="store_true")

    args = parser.parse_args()

    scene_root = f"{args.root_dir}/{args.scene}"
    extracted_path = f"{scene_root}/{args.scene}_extracted"
    mask_path = f"{scene_root}/{args.scene}_mask"
    save_dir_output = f"{args.save_dir_output}/{args.scene}"
    if not args.save_dir_npy:
        save_npy_new = f"{scene_root}/{args.scene}_npy"
    else:
        save_npy_new = f"{scene_root}/{args.save_dir_npy}"
    if not args.save_dir_rgb:
        save_rgb_new = f"{scene_root}/{args.scene}_rgb"
    else:
        save_rgb_new = f"{scene_root}/{args.save_dir_rgb}"
    test_save_path = args.save_dir_output
    samples_per_split = args.samples

    splits = ["train", "val", "test"]

    dataset = load_synthetic_dataset(extracted_path, samples_per_split)

    for split in splits:
        for idx, (cube, view_name) in enumerate(
            zip(dataset[split]["cubes"], dataset[split]["view_names"])
        ):
            if args.run_diag:
                test_save_path_image = (
                    f"{test_save_path}/{args.scene}/{split}-{args.norm}"
                )
                print(f"Cube Shape {cube.shape}")
                mask = np.ones((cube.shape[0], cube.shape[1]))
                if args.mask:
                    mask = load_mask(mask_path, split, idx)
                print(f"Mask Shape {mask.shape}")
                histogram_intensity(cube, test_save_path_image, view_name, mask)
                diagnostic_compare_normalizations(cube, test_save_path_image, view_name)

            else:
                if args.norm == "log":
                    cube_norm = log_normalization(cube)
                elif args.norm == "min-max":
                    cube_norm = min_max_normalization(cube, args.use_percentile)
                elif args.norm == "clamp":
                    cube_norm = np.clip(cube, 0.0, 1.0)
                elif args.norm == "svn":
                    cube_norm = snv_transformation(cube)

                if args.save_rgb:
                    cube_rgb = spectrum_to_rgb(cube_norm)
                    save_rgb(cube_rgb, f"{save_rgb_new}/{split}", view_name)

                if args.save_npy:
                    save_cube_npy(cube_norm, f"{save_npy_new}/{split}", view_name)
                    meta_dir = f"{save_npy_new}/{split}"
                    os.makedirs(meta_dir, exist_ok=True)
                    meta_path = os.path.join(meta_dir, f"{view_name}_norm.txt")

                    with open(meta_path, "w") as f:
                        f.write(f"Normalization method used: {args.norm}\n")
                        f.write(f"Target scene: {args.scene}\n")
                        f.write(
                            f"Use percentile flag: {args.use_percentile}\n If it is zero the min max went raw"
                        )


if __name__ == "__main__":
    main()
    # python python load_synthetic.py --scene ajar --run-diag --save-dir-output test --norm min-max --samples 2
    # Ajar Min Max Raw Normalization an save it in ajar_npy_3
    # python load_synthetic.py --scene ajar --norm min-max --save-dir-npy ajar_npy_3 --save-npy
