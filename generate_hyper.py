import argparse
import csv
import glob
import json
import os


def generate_hyperparameter_csv(base_dir, output_filepath):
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

    print(f"Scanning base directory: {base_dir}")
    all_runs_data = []

    for run_folder in os.listdir(base_dir):
        run_path = os.path.join(base_dir, run_folder)
        if not os.path.isdir(run_path):
            continue

        config_path = os.path.join(run_path, "config.txt")
        if not os.path.exists(config_path):
            continue

        # Initialize dictionary for this run
        run_data = {"Run Folder": run_folder}
        for key in target_keys:
            run_data[key] = "N/A"
        run_data["PSNR Mean"] = "N/A"
        run_data["Evaluation Step"] = "N/A"

        # Parse config.txt
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, val = line.split(":", 1)
                    key = key.strip()
                    val = val.strip()
                    if key in target_keys:
                        if key == "NPY Directory":
                            # Rejoin as string instead of a list
                            val = val.split("_")[-2:]
                        run_data[key] = val

        # Find max evaluation step and parse metrics.json
        renders_dir = os.path.join(run_path, "renders")
        metrics_files = glob.glob(os.path.join(renders_dir, "val_step*_metrics.json"))

        if metrics_files:
            steps = []
            for mf in metrics_files:
                basename = os.path.basename(mf)
                try:
                    step_str = basename.replace("val_step", "").replace(
                        "_metrics.json", ""
                    )
                    steps.append(int(step_str))
                except ValueError:
                    pass

            if steps:
                last_step = max(steps)
                run_data["Evaluation Step"] = str(last_step)
                metrics_path = os.path.join(
                    renders_dir, f"val_step{last_step}_metrics.json"
                )

                if os.path.exists(metrics_path):
                    with open(metrics_path, "r", encoding="utf-8") as f:
                        metrics = json.load(f)
                        psnr = metrics.get("psnr_mean", "N/A")
                        # Format float cleanly if applicable
                        if isinstance(psnr, float):
                            run_data["PSNR Mean"] = f"{psnr:.4f}"
                        else:
                            run_data["PSNR Mean"] = str(psnr)

        all_runs_data.append(run_data)

    # Sort runs by PSNR descending (putting N/A and errors at the bottom)
    def get_psnr(run_dict):
        val = run_dict.get("PSNR Mean", "N/A")
        try:
            return float(val)
        except ValueError:
            return -1.0

    all_runs_data.sort(key=get_psnr, reverse=True)

    # Write results to CSV file
    headers = ["Run Folder", "PSNR Mean", "Evaluation Step"] + target_keys

    with open(output_filepath, "w", encoding="utf-8", newline="") as f:
        # csv.DictWriter cleanly handles the dictionary data and proper escaping
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()

        for data in all_runs_data:
            # Ensure every header key exists in the row being written
            row = {h: data.get(h, "N/A") for h in headers}
            writer.writerow(row)

    print(f"✅ Generated hyperparameter summary at: {output_filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract hyperparameters and metrics to a summary CSV file."
    )
    parser.add_argument(
        "-b",
        "--base_dir",
        type=str,
        default="/storage/cvail01-disk01/all_results_HSI/ajar-results/ajar-unmixing/mcmc",
        help="Base directory containing MCMC runs.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="hyperparameter_summary.csv",
        help="Output filepath for the summary.",
    )
    args = parser.parse_args()

    generate_hyperparameter_csv(args.base_dir, args.output)
