import os

import numpy as np
import spectral

from utils import min_max_normalization, save_rgb
from utils_color_bayspec import spectrum_to_rgb

# --- Paths ---
extracted_angle_0 = (
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_extracted/0"
)
inspection_out_dir = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_rgb/angle_0_inspection"

# Suspected indices to flag in the console
suspect_indices = {14, 20, 33, 34, 58}


def has_valid_hsi_files(folder_path):
    """Checks if a folder contains both a .bin and .hdr file."""
    try:
        files = os.listdir(folder_path)
        has_bin = any(f.endswith(".bin") for f in files)
        has_hdr = any(f.endswith(".hdr") for f in files)
        return has_bin and has_hdr
    except Exception:
        return False


def load_envi_cube(capture_folder_path):
    """Loads an ENVI format hyperspectral cube (.hdr + .bin) into a numpy array."""
    hdr_path = os.path.join(capture_folder_path, "spectral_image_processed_image.hdr")
    bin_path = os.path.join(capture_folder_path, "spectral_image_processed_image.bin")

    img = spectral.envi.open(hdr_path, image=bin_path)
    cube = img.load()
    return np.array(cube, dtype=np.float32)


def main():
    os.makedirs(inspection_out_dir, exist_ok=True)
    print(f"Scanning Angle 0 in: {extracted_angle_0}")

    if not os.path.exists(extracted_angle_0):
        print("Directory not found!")
        return

    # Get chronologically sorted valid HSI folders
    subdirs = [
        d
        for d in os.listdir(extracted_angle_0)
        if os.path.isdir(os.path.join(extracted_angle_0, d))
    ]
    valid_folders = sorted(
        [d for d in subdirs if has_valid_hsi_files(os.path.join(extracted_angle_0, d))]
    )

    total_folders = len(valid_folders)
    print(f"Found {total_folders} valid HSI folders. Beginning RGB extraction...\n")

    for idx, folder_name in enumerate(valid_folders, 1):
        folder_path = os.path.join(extracted_angle_0, folder_name)

        # Name the output file with the sequential index
        out_name = f"{idx:03d}_{folder_name}"

        # Flag suspected duplicates in the terminal
        if idx in suspect_indices:
            print("======================================================")
            print(f"⚠️  SUSPECTED DUPLICATE AREA REACHED: Index {idx}")
            print("======================================================")

        print(f"[{idx:03d}/{total_folders}] Generating RGB for: {folder_name} ...")

        try:
            # Load and normalize
            cube = load_envi_cube(folder_path)
            cube_norm = min_max_normalization(cube, use_percentile=True)

            # Convert to RGB and save
            cube_rgb = spectrum_to_rgb(
                cube_norm, start=400.87586751566, end=1087.00316445256, bands=141
            )
            save_rgb(cube_rgb, inspection_out_dir, out_name)

            del cube, cube_norm, cube_rgb

        except Exception as e:
            print(f"  [ERROR] Failed to process {folder_name}: {e}")

    print(f"\n✅ Done! Check the '{inspection_out_dir}' folder.")
    print(
        "Compare the sequential images (e.g., 014 vs 015, 033 vs 034) to manually identify and delete the bad folders."
    )


if __name__ == "__main__":
    main()
