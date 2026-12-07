import argparse
import glob
import json
import math
import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from PIL import Image


def process_folder(run_folder, base_mcmc_dir, target_keys, skip=False):
    run_path = os.path.join(base_mcmc_dir, run_folder)

    # Skip if it's not a directory
    if not os.path.isdir(run_path):
        print(f"Skipping: {run_folder} is not a valid directory.")
        return

    # Check for existing summary
    if (
        os.path.exists(os.path.join(run_path, "experiment_summary_visual.png"))
        and not skip
    ):
        print(f"Skipping: {run_folder} already has 'experiment_summary_visual.png'.")
        return

    config_path = os.path.join(run_path, "config.txt")

    # Skip if no config.txt exists
    if not os.path.exists(config_path):
        print(f"Skipping: No config.txt found in {run_folder}.")
        return

    print(f"Processing: {run_folder} ...")

    # Initialize required keys with None
    required_keys = {key: None for key in target_keys}

    # Parse config.txt
    with open(config_path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                key, val = line.split(":", 1)
                key = key.strip()
                val = val.strip()
                if key in required_keys:
                    if key == "NPY Directory":
                        val = val.split("_")[:-2]
                        print(f"NPY {val}")
                    required_keys[key] = val

    # Check for missing parameters
    missing_params = [k for k, v in required_keys.items() if v is None]
    if missing_params:
        print(f"  ↳ Warning: Missing parameters in config: {', '.join(missing_params)}")

    # Dynamically find the LAST step based on available metrics files
    renders_dir = os.path.join(run_path, "renders")
    metrics_files = glob.glob(os.path.join(renders_dir, "val_step*_metrics.json"))

    if not metrics_files:
        print(f"  ↳ Warning: No metrics files found in {renders_dir}. Skipping.")
        return

    # Extract step numbers to find the maximum (last) step
    steps = []
    for mf in metrics_files:
        basename = os.path.basename(mf)
        try:
            step_str = basename.replace("val_step", "").replace("_metrics.json", "")
            steps.append(int(step_str))
        except ValueError:
            pass

    if not steps:
        print("  ↳ Warning: Could not parse step numbers. Skipping.")
        return

    last_step = max(steps)
    metrics_path = os.path.join(renders_dir, f"val_step{last_step}_metrics.json")

    # Parse the last metrics file to get psnr_mean
    psnr_mean = None
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
            psnr_mean = metrics.get("psnr_mean", "N/A")

    # Find corresponding segmentation images for the last step
    seg_dir = os.path.join(run_path, "segmentation")

    norm_pattern = os.path.join(seg_dir, f"step_{last_step:06d}_*'NORMALIZED*.png")
    unnorm_pattern = os.path.join(seg_dir, f"step_{last_step:06d}_*'UNORMALIZED*.png")

    norm_matches = glob.glob(norm_pattern)
    unnorm_matches = glob.glob(unnorm_pattern)
    print(f"norm_matches {norm_matches}")

    norm_img_path = norm_matches[0] if norm_matches else None
    unnorm_img_path = unnorm_matches[0] if unnorm_matches else None

    # Generate the Visualization Layout
    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(f"Experiment Summary: {run_folder}", fontsize=16, fontweight="bold")

    # Column 1: Text Summary
    ax_text = fig.add_subplot(1, 3, 1)
    ax_text.axis("off")

    info_text = f"EVALUATION STEP: {last_step}\n"
    info_text += "──────────────────────────\n"
    info_text += "METRICS\n"
    info_text += "──────────────\n"
    if isinstance(psnr_mean, float):
        info_text += f"PSNR Mean: {psnr_mean:.4f}\n\n"
    else:
        info_text += f"PSNR Mean: {psnr_mean}\n\n"

    info_text += "CONFIGURATION\n"
    info_text += "──────────────\n"
    for k, v in required_keys.items():
        val_str = v if v is not None else "N/A"
        info_text += f"{k}: {val_str}\n"

    ax_text.text(
        0.05, 0.95, info_text, fontsize=11, va="top", ha="left", family="monospace"
    )

    # Column 2: Normalized Image
    ax_norm = fig.add_subplot(1, 3, 2)
    if norm_img_path and os.path.exists(norm_img_path):
        img_norm = mpimg.imread(norm_img_path)
        ax_norm.imshow(img_norm)
        ax_norm.set_title(
            f"NORMALIZED\n({os.path.basename(norm_img_path)})", fontsize=10
        )
    else:
        ax_norm.text(0.5, 0.5, "Normalized Image\nNot Found", ha="center", va="center")
    ax_norm.axis("off")

    # Column 3: Unnormalized Image
    ax_unnorm = fig.add_subplot(1, 3, 3)
    if unnorm_img_path and os.path.exists(unnorm_img_path):
        img_unnorm = mpimg.imread(unnorm_img_path)
        ax_unnorm.imshow(img_unnorm)
        ax_unnorm.set_title(
            f"UNORMALIZED\n({os.path.basename(unnorm_img_path)})", fontsize=10
        )
    else:
        ax_unnorm.text(
            0.5, 0.5, "Unnormalized Image\nNot Found", ha="center", va="center"
        )
    ax_unnorm.axis("off")

    # Save output image
    plt.tight_layout()
    output_filename = "experiment_summary_visual.png"
    output_path = os.path.join(run_path, output_filename)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  ✅ Saved visual to: {output_path}")


def create_master_grid(base_dir, output_filepath="master_analysis_grid.png", columns=1):
    print(f"Scanning for summary images in {base_dir}...")

    # Find all generated experiment summaries recursively
    search_pattern = os.path.join(base_dir, "**", "experiment_summary_visual.png")
    image_paths = sorted(glob.glob(search_pattern, recursive=True))

    if not image_paths:
        print("❌ No 'experiment_summary_visual.png' files found.")
        return

    print(f"Found {len(image_paths)} images. Stitching them together...")

    # Open all images
    images = [Image.open(p) for p in image_paths]

    # Standardize cell size based on the maximum dimensions found
    max_width = max(img.width for img in images)
    max_height = max(img.height for img in images)

    # Calculate the final canvas size
    rows = math.ceil(len(images) / columns)
    grid_width = columns * max_width
    grid_height = rows * max_height

    # Create a giant blank white canvas
    master_canvas = Image.new("RGB", (grid_width, grid_height), color="white")

    # Paste each image into its designated grid slot
    for idx, img in enumerate(images):
        row = idx // columns
        col = idx % columns

        x_offset = col * max_width
        y_offset = row * max_height

        master_canvas.paste(img, (x_offset, y_offset))

    # Save the massive image (Note: For very large files, PIL handles PNGs well)
    master_canvas.save(output_filepath)
    print(f"✅ Master grid successfully saved to: {output_filepath}")


def analyze_clusters_by_config(base_dir, target_keys, columns=1):
    print(f"\n🔍 Starting clustering analysis in {base_dir}...")

    # 1. Initialize dictionary to hold our clusters: { parameter_name: { parameter_value: [image_paths] } }
    clusters = {key: {} for key in target_keys}

    # 2. Scan directories and group by parameters
    for run_folder in os.listdir(base_dir):
        run_path = os.path.join(base_dir, run_folder)
        if not os.path.isdir(run_path):
            continue

        config_path = os.path.join(run_path, "config.txt")
        summary_image_path = os.path.join(run_path, "experiment_summary_visual.png")

        # Only process runs that have both the config and the generated visual
        if not os.path.exists(config_path) or not os.path.exists(summary_image_path):
            continue

        # Parse config.txt for this run
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, val = line.split(":", 1)
                    key = key.strip()
                    val = val.strip()

                    # If it's a target parameter, add the image path to the respective cluster
                    if key in clusters:
                        if val not in clusters[key]:
                            clusters[key][val] = []
                        clusters[key][val].append(summary_image_path)

    # 3. Generate a grid for each cluster
    output_dir = os.path.join(base_dir, "clustering_analysis")
    os.makedirs(output_dir, exist_ok=True)

    for param_key, value_dict in clusters.items():
        for param_val, image_paths in value_dict.items():
            if not image_paths:
                continue

            # Clean up strings to make safe filenames
            safe_key = param_key.replace(" ", "_").lower()
            safe_val = str(param_val).replace(" ", "_").replace("/", "-").lower()
            output_filepath = os.path.join(
                output_dir, f"cluster_{safe_key}_{safe_val}.png"
            )

            print(
                f"Stitching {len(image_paths)} experiments for {param_key} = {param_val}..."
            )

            # Stitching logic based on your master grid approach
            images = [Image.open(p) for p in image_paths]
            max_width = max(img.width for img in images)
            max_height = max(img.height for img in images)

            rows = math.ceil(len(images) / columns)
            grid_width = columns * max_width
            grid_height = rows * max_height

            master_canvas = Image.new("RGB", (grid_width, grid_height), color="white")

            for idx, img in enumerate(images):
                row = idx // columns
                col = idx % columns
                x_offset = col * max_width
                y_offset = row * max_height
                master_canvas.paste(img, (x_offset, y_offset))

            master_canvas.save(output_filepath)
            print(f"  ✅ Saved clustered view to: {output_filepath}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate experiment visual summaries."
    )
    parser.add_argument(
        "-f",
        "--folder",
        type=str,
        default=None,
        help="Optional: Specific folder name inside base directory to process (e.g., 'exp_01').",
    )
    parser.add_argument(
        "-b",
        "--base_dir",
        type=str,
        default="/storage/cvail01-disk01/all_results_HSI/ajar-results/ajar-unmixing/mcmc",
        help="Base directory containing MCMC runs.",
    )
    parser.add_argument("--n-skip", action="store_true")
    args = parser.parse_args()

    target_keys = [
        "Opacity Reg Option",
        "Noise LR",
        "Refine Start Iter",
        "Refine Stop Iter",
        "Min Opacity",
        "Phi Reg",
        "Abundances Reg",
        "Opacity Reg",
        "Initial Temperature Start",
        "Initial Temperature End",
        "Num Endmembers",
        "Logit Normalization",
        "Initial Endmember Initialization",
        "Unmixing Model",
        "NPY Directory",
    ]

    if args.folder:
        # Process a single target folder
        print(f"Targeting single folder: {args.folder}")
        process_folder(args.folder, args.base_dir, target_keys, args.n_skip)
        os.remove(f"{args.base_dir}/{args.folder}/experiment_summary_visual.png")
    else:
        # Process all folders
        print(f"Scanning base directory: {args.base_dir}")
        for run_folder in os.listdir(args.base_dir):
            process_folder(run_folder, args.base_dir, target_keys)
        analyze_clusters_by_config(args.base_dir, target_keys=target_keys)

        create_master_grid(args.base_dir)
    print("\n🎉 Processing complete!")


if __name__ == "__main__":
    main()
