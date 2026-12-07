import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spectral
from PIL import Image
from scipy import ndimage

from utils import (
    diagnostic_compare_normalizations,
    log_normalization,
    normalize_per_image,
    save_cube_npy,
    save_rgb,
    snv_transformation,
)
from utils_color import spectrum_to_rgb


def stream_hsi_views(scene_root, scene_name):
    """
    Scans angle folders (e.g., -20, 0, 20, 40, etc.) and yields
    tuples of (angle_folder_name, capture_folder_path).
    """
    views = []

    # 🛑 Add the exact names of the duplicate folders you want to completely skip.
    # They will be ignored and will NOT be processed into RGB or NPY.
    if scene_name == "pinecone":
        IGNORE_FOLDERS = {  # pineconedataset
            "spectral_image_20240229_151138_gain_3.0_exp_45.0_temp_40.3",  # Duplicate of 37
            "spectral_image_20240229_151143_gain_3.0_exp_45.0_temp_40.3",  # Duplicate of 38
            "spectral_image_20240229_150632_gain_3.0_exp_45.0_temp_40.4",  # 21
            "spectral_image_20240229_150439_gain_3.0_exp_45.0_temp_40.5",  # 14
            "spectral_image_20240229_150440_gain_3.0_exp_45.0_temp_40.5",  # 15
            "spectral_image_20240229_151717_gain_3.0_exp_45.0_temp_43.1",  # 58
            # "spectral_image_20240229_151042_gain_3.0_exp_45.0_temp_40.2" # 33
        }
    elif scene_name == "anacampseros" or scene_name == "caladium":
        IGNORE_FOLDERS = {}
    if not os.path.exists(scene_root):
        return views

    angle_dirs = sorted(
        [
            d
            for d in os.listdir(scene_root)
            if os.path.isdir(os.path.join(scene_root, d))
        ]
    )

    for angle in angle_dirs:
        if angle == "-20":
            continue
        angle_path = os.path.join(scene_root, angle)
        # Find capture folders inside each angle folder
        capture_dirs = sorted(
            [
                c
                for c in os.listdir(angle_path)
                if os.path.isdir(os.path.join(angle_path, c))
            ]
        )

        for cap in capture_dirs:
            # Skip the specific duplicate folders
            if angle == "0" and cap in IGNORE_FOLDERS:
                print(f" [SKIP] Ignoring duplicate capture: {cap}")
                continue

            cap_path = os.path.join(angle_path, cap)
            views.append((angle, cap_path))

    return views


def save_infrared_heatmap(cube_norm, save_path, view_name, start_wave, end_wave, bands):
    """
    Isolates the infrared bands (>750nm), averages them, and saves a false-color heatmap.
    """
    # Create the wavelength array to figure out which bands are IR
    wavelengths = np.linspace(start_wave, end_wave, bands)

    # Find the indices of bands that are strictly in the infrared range (>= 750 nm)
    ir_indices = np.where(wavelengths >= 750.0)[0]

    if len(ir_indices) == 0:
        print(
            f"\n[WARNING] No infrared bands found in the {start_wave}-{end_wave} range."
        )
        return

    # Slice out the IR bands.
    # Remember: shape is (Height, Width, Bands) where index 0 is rows and index 1 is columns.
    ir_cube = cube_norm[:, :, ir_indices]

    # Calculate the mean intensity across the IR bands for each pixel
    ir_image_2d = np.mean(ir_cube, axis=-1)

    # Save using Matplotlib with a heatmap colormap ('magma' works well for IR visualization)
    os.makedirs(save_path, exist_ok=True)
    out_file = os.path.join(save_path, f"{view_name}_ir.png")
    print(f"Saving Infrared in {save_path}/{view_name}_ir.png")

    plt.imsave(out_file, ir_image_2d, cmap="magma")


def segment_all_bands_near_zero(
    cube,
    tolerance=0.09,
    save_path="mask_result.png",
):
    """
    Masks out pixels where the spectral signature across ALL bands is close to 0
    and saves a visual diagnostic plot of the result.

    Parameters:
    -----------
    cube : np.ndarray
        The HSI data cube of shape (H, W, Bands).
    tolerance : float
        The threshold boundary around zero.
    save_path : str
        The file path where the diagnostic plot image will be saved.

    Returns:
    --------
    foreground_mask : np.ndarray (bool)
        A 2D binary mask of shape (H, W). True for foreground, False for background.
    """
    # 1. Clip negative sensor noise artifacts to absolute zero
    clean_cube = np.maximum(0, cube)

    # 2. Check where values are less than or equal to your noise tolerance
    is_near_zero = clean_cube <= tolerance

    # 3. Identify pixels where ALL bands evaluated to True (background noise)
    background_mask = np.all(is_near_zero, axis=-1)

    # 4. Invert the mask so that anything NOT purely noise is kept as foreground
    foreground_mask = ~background_mask

    # 5
    opened_mask = ndimage.binary_opening(foreground_mask, structure=np.ones((3, 3)))
    smoothed_mask = ndimage.binary_closing(opened_mask, structure=np.ones((5, 5)))
    filled_mask = ndimage.binary_fill_holes(smoothed_mask)

    foreground_mask = (filled_mask * 255.0).astype(np.uint8)

    img = Image.fromarray(foreground_mask)
    img.save(str(f"{save_path}.png"))

    print(f"Mask calculated and plot successfully saved to: {save_path}")


def apply_background_mask(cube, percentile=62):
    mean_intensity = np.mean(cube, axis=-1)
    pixel_std = np.std(cube, axis=-1)

    threshold = np.percentile(pixel_std, percentile)
    print(
        f"Threshold Mean intensity {np.mean(mean_intensity):.4f} Threshold {threshold:.4f}"
    )

    # 1. Create the initial raw boolean mask
    raw_mask = pixel_std > threshold

    # 2. OPEN FIRST: Remove isolated noise pixels before they can clump together
    opened_mask = ndimage.binary_opening(raw_mask, structure=np.ones((3, 3)))

    # 3. CLOSE SECOND: Smooth the remaining valid mask (the object) and fill small gaps
    smoothed_mask = ndimage.binary_closing(opened_mask, structure=np.ones((5, 5)))

    # 4. FILL HOLES: Fill any large enclosed gaps inside the object
    filled_mask = ndimage.binary_fill_holes(smoothed_mask)

    # 5. CONNECTED COMPONENTS: Keep ONLY the largest contiguous object
    labeled_mask, num_features = ndimage.label(filled_mask)
    if num_features > 0:
        # Count the size (number of pixels) of each labeled cluster
        component_sizes = np.bincount(labeled_mask.ravel())

        # The background is label 0. Set its size to 0 so we don't accidentally pick it.
        component_sizes[0] = 0

        # Find the label number of the largest remaining component (your pinecone)
        largest_component_label = component_sizes.argmax()

        # Create the final mask by keeping only pixels that match the largest label
        final_mask = labeled_mask == largest_component_label
    else:
        # Fallback just in case the image is completely black
        final_mask = filled_mask

    # 6. Apply the mask to the cube
    masked_cube = cube * final_mask[..., np.newaxis]

    return masked_cube, final_mask


def spectral_signature_pixel_plot(cube, pixel_coordinates: tuple, save_path):
    H, W, B = cube.shape
    x, y = pixel_coordinates

    # In images, x is the column (W) and y is the row (H).
    # Array indexing requires [row, column], so we use [y, x].
    spectral_signature = cube[y, x, :]

    # Create a fresh figure and axis
    fig, ax = plt.subplots(figsize=(8, 4))

    # Plot the bands on the X-axis and reflectance values on the Y-axis
    ax.plot(
        range(B),
        spectral_signature,
        color="crimson",
        linewidth=2,
        label=f"Pixel ({x}, {y})",
    )

    # Label the plot accurately
    ax.set_title(f"Spectral Signature Profile at Pixel Coordinates ({x}, {y})")
    ax.set_xlabel("Spectral Band Index")
    ax.set_ylabel("Reflectance Value")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    # Adjust layout so labels don't get cut off
    plt.tight_layout()

    # Save the figure to your local directory
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    # Close the plot to free up memory
    plt.close(fig)
    print(f"Successfully saved spectral plot to: {save_path}")


def load_envi_cube(capture_folder_path):
    """
    Loads an ENVI format hyperspectral cube (.hdr + .bin) into a numpy array.
    """
    hdr_path = os.path.join(capture_folder_path, "spectral_image_processed_image.hdr")
    bin_path = os.path.join(capture_folder_path, "spectral_image_processed_image.bin")

    if not os.path.exists(hdr_path):
        raise FileNotFoundError(f"Missing header file at {hdr_path}")
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"Missing binary file at {bin_path}")

    # Explicitly pass the binary file path using the `image` argument
    img = spectral.envi.open(hdr_path, image=bin_path)

    cube = img.load()  # Loads into a NumPy array of shape (Height, Width, Bands)
    return np.array(cube, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Process HSI NeRF Dataset (ENVI format)"
    )
    parser.add_argument(
        "--root-dir", type=str, default="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA"
    )
    parser.add_argument(
        "--scene", type=str, default=["pinecone", "anacampseros", "caladium"]
    )
    parser.add_argument("--save-dir-npy", type=str, default="")
    parser.add_argument("--save-dir-rgb", type=str, default="")
    parser.add_argument("--save-dir-mask", type=str, default="")
    parser.add_argument("--save-dir-ir", type=str, default="")
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Limit number of samples to process for debugging",
    )
    parser.add_argument(
        "--save-ir",
        action="store_true",
        help="Save a false-color heatmap of the infrared bands",
    )
    parser.add_argument("--save-mask", action="store_true")
    parser.add_argument(
        "--norm",
        type=str,
        default="min-max",
        choices=["min-max", "log", "clamp", "svn"],
    )

    parser.add_argument("--run-diag", action="store_true")
    parser.add_argument("--save-npy", action="store_true")
    parser.add_argument("--save-rgb", action="store_true")
    parser.add_argument("--use-percentile", type=float, default=0.0)
    parser.add_argument(
        "--pixels-set",
        type=lambda s: tuple(map(int, s.split(","))),
        help="Pixel coordinates as x,y (e.g., 100,200)",
    )
    parser.add_argument("--percentile-mask", type=float, default=50.0)
    args = parser.parse_args()

    scene_root = os.path.join(args.root_dir, args.scene)
    save_npy_path = os.path.join(scene_root, args.save_dir_npy)
    save_rgb_path = os.path.join(scene_root, args.save_dir_rgb)
    test_path_image = os.path.join(args.root_dir, "test", args.scene)
    save_ir_path = os.path.join(scene_root, args.save_dir_ir)  # New IR path
    save_dir_mask = os.path.join(scene_root, args.save_dir_mask)

    if args.save_npy:
        os.makedirs(save_npy_path, exist_ok=True)
    if args.save_rgb:
        os.makedirs(save_rgb_path, exist_ok=True)
    if args.run_diag:
        os.makedirs(test_path_image, exist_ok=True)
    if args.save_ir:
        os.makedirs(save_ir_path, exist_ok=True)

    # 1. Stream view paths across all angle directories
    all_views = stream_hsi_views(f"{scene_root}/{args.scene}_extracted", args.scene)
    if args.samples:
        all_views = all_views[: args.samples]

    total_views = len(all_views)
    print(f"Found {total_views} total captures across angles for scene {args.scene}.")

    # Global counter for sequential naming across all angles
    view_index = 1

    for idx, (angle, capture_folder_path) in enumerate(all_views):
        # Normalize the name to degree_view_{}
        view_name = f"frame_{view_index:05d}"

        print(
            f" -> Loading & Processing [{idx + 1}/{total_views}] Angle {angle}: {view_name}",
            end="\r",
        )

        # 2. Lazy Load specific ENVI cube, with error handling for missing files
        try:
            cube = load_envi_cube(capture_folder_path)
            if args.percentile_mask == 0.0:
                pass
            else:
                cube, mask = apply_background_mask(cube, args.percentile_mask)

        except FileNotFoundError as e:
            print(f"\n[WARNING] Skipping {capture_folder_path}: {e}")
            continue  # Skip the rest of this loop iteration and move to the next folder

        # 3. Apply Normalization Inline
        if args.norm == "log":
            cube_norm = log_normalization(cube)
        elif args.norm == "min-max":
            cube_norm = normalize_per_image(cube, percentile=args.use_percentile)
        elif args.norm == "clamp":
            cube_norm = np.clip(cube, 0.0, 1.0)
        elif args.norm == "svn":
            cube_norm = snv_transformation(cube)

        if args.run_diag:
            test_save_path_image = os.path.join(
                test_path_image, f"{view_name}_{args.norm}"
            )

            diagnostic_compare_normalizations(
                cube,
                str(test_save_path_image),
                view_name,
            )
            if args.pixels_set:
                spectral_signature_pixel_plot(
                    cube,
                    args.pixels_set,
                    f"{test_save_path_image}/{view_name}_spectral_signature.png",
                )
                print(
                    f"Pixel spectral signature saved {test_save_path_image}/spectral_signature.png"
                )
                segment_all_bands_near_zero(
                    cube,
                    save_path=f"{test_save_path_image}/{view_name}_mask.png",
                )
            continue

        if args.save_mask:
            os.makedirs(save_dir_mask, exist_ok=True)
            segment_all_bands_near_zero(
                cube_norm, save_path=f"{save_dir_mask}/{view_name}_mask"
            )

        if args.save_ir:
            save_infrared_heatmap(
                cube_norm,
                save_ir_path,
                view_name,
                start_wave=400.87586751566,
                end_wave=1087.00316445256,
                bands=141,
            )

        if args.save_rgb:
            cube_rgb = spectrum_to_rgb(
                cube_norm, start=400.87586751566, end=1087.00316445256, bands=141
            )
            # This will save directly into `save_rgb_path` (e.g., pinecone_rgb/)
            filename = Path(capture_folder_path).stem
            save_rgb(cube_rgb, save_rgb_path, view_name)

        if args.save_npy:
            # This will save directly into `save_npy_path` (e.g., pinecone_npy/)
            save_cube_npy(cube_norm, save_npy_path, view_name)

        del cube, cube_norm
        view_index += 1

    print("\nProcessing complete!")
    if args.save_npy:
        info_file_path = os.path.join(save_npy_path, "info.txt")
        with open(info_file_path, "w") as f:
            f.write(f"Normalization method used: {args.norm}\n")
            f.write(f"Target scene: {args.scene}\n")


if __name__ == "__main__":
    main()
