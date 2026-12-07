import os
from pathlib import Path

import cv2
import Imath
import matplotlib.pyplot as plt
import numpy as np
import OpenEXR
from PIL import Image

# Read One EXR File

# ============================================================================
# NEW NORMALIZATION FUNCTIONS
# ============================================================================


def normalize_per_image(
    cube: np.ndarray, percentile: float | None = None, eps: float = 1e-8
) -> np.ndarray:
    """
    ONE scalar min/max computed over the whole cube (all bands, all pixels).

    percentile=None -> raw min/max, nothing clipped (use this by default
        for synthetic data where every reflectance value matters).
    percentile=99.5 -> clip to [100-p, p] percentiles before rescaling
        (only if you deliberately want to suppress specular outliers).
    """
    x = np.maximum(cube, 0.0)
    if percentile is None:
        x_min, x_max = np.min(x), np.max(x)
    else:
        x_min = np.percentile(x, 100.0 - percentile)
        x_max = np.percentile(x, percentile)
    return np.clip((x - x_min) / (x_max - x_min + eps), 0.0, 1.0)


def normalize_per_band(
    cube: np.ndarray, percentile: float | None = None, eps: float = 1e-8
) -> np.ndarray:
    """
    Independent min/max PER BAND, computed from that band only.
    (Fixes the old min_max_normalization_per_band bug, which used
    np.percentile(x, ...) on the whole cube for every band.)
    """
    x = np.maximum(cube, 0.0)
    out = np.empty_like(x, dtype=np.float32)
    for b in range(x.shape[-1]):
        band = x[..., b]
        if percentile is None:
            b_min, b_max = np.min(band), np.max(band)
        else:
            b_min = np.percentile(band, 100.0 - percentile)
            b_max = np.percentile(band, percentile)
        out[..., b] = (band - b_min) / (b_max - b_min + eps)
    return np.clip(out, 0.0, 1.0)


def compute_global_stats(
    cache_dir,
    splits=("train",),
    per_band: bool = False,
    percentile: float | None = None,
    sample_stride: int = 1,
    max_samples_for_percentile: int = 2_000_000,
):
    """
    Scan the cached dataset ONCE (memory-mapped, one view at a time) and
    compute stats to be reused identically across train/val/test. This is
    required for multi-view photometric consistency in Gaussian Splatting.

    percentile=None -> EXACT streamed min/max (no data thrown away, no
        sampling needed, memory safe).
    percentile=99.5 -> approximate percentile clip via pixel sampling
        (exact percentiles need the full array in memory, so this samples
        views with sample_stride and caps total collected pixels).
    """
    from pathlib import Path

    cache_dir = Path(cache_dir)

    if percentile is None:
        global_min = global_max = None
        band_min = band_max = None

        for split in splits:
            cube_path = cache_dir / f"{split}.npy"
            if not cube_path.exists():
                continue
            cubes = np.load(cube_path, mmap_mode="r")

            for i in range(0, cubes.shape[0], sample_stride):
                cube = np.maximum(np.asarray(cubes[i]), 0.0)
                if per_band:
                    b_min, b_max = cube.min(axis=(0, 1)), cube.max(axis=(0, 1))
                    band_min = (
                        b_min if band_min is None else np.minimum(band_min, b_min)
                    )
                    band_max = (
                        b_max if band_max is None else np.maximum(band_max, b_max)
                    )
                else:
                    v_min, v_max = cube.min(), cube.max()
                    global_min = v_min if global_min is None else min(global_min, v_min)
                    global_max = v_max if global_max is None else max(global_max, v_max)

        stats = (
            {"min": band_min.tolist(), "max": band_max.tolist(), "per_band": True}
            if per_band
            else {"min": float(global_min), "max": float(global_max), "per_band": False}
        )
    else:
        low_p = 100.0 - percentile
        samples, n_collected = [], 0

        for split in splits:
            cube_path = cache_dir / f"{split}.npy"
            if not cube_path.exists():
                continue
            cubes = np.load(cube_path, mmap_mode="r")

            for i in range(0, cubes.shape[0], sample_stride):
                cube = np.maximum(np.asarray(cubes[i]), 0.0)
                flat = (
                    cube.reshape(-1, cube.shape[-1]) if per_band else cube.reshape(-1)
                )
                samples.append(flat)
                n_collected += flat.shape[0]
                if n_collected >= max_samples_for_percentile:
                    break

        samples = np.concatenate(samples, axis=0)
        if per_band:
            stats = {
                "min": np.percentile(samples, low_p, axis=0).tolist(),
                "max": np.percentile(samples, percentile, axis=0).tolist(),
                "per_band": True,
            }
        else:
            stats = {
                "min": float(np.percentile(samples, low_p)),
                "max": float(np.percentile(samples, percentile)),
                "per_band": False,
            }

    stats["percentile"] = percentile
    stats["splits_used"] = list(splits)
    return stats


def normalize_min_max_global(
    cube: np.ndarray, stats: dict, eps: float = 1e-8
) -> np.ndarray:
    """Apply PRECOMPUTED dataset-wide stats (from compute_global_stats) to one cube."""
    x = np.maximum(cube, 0.0)
    if stats["per_band"]:
        mins = np.asarray(stats["min"], dtype=np.float32)[None, None, :]
        maxs = np.asarray(stats["max"], dtype=np.float32)[None, None, :]
    else:
        mins, maxs = stats["min"], stats["max"]
    return np.clip((x - mins) / (maxs - mins + eps), 0.0, 1.0)


def save_global_stats(stats: dict, cache_dir, tag: str = "global"):
    import json
    from pathlib import Path

    cache_dir = Path(cache_dir)
    path = cache_dir / f"{tag}_norm_stats.json"
    with open(path, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"[GLOBAL STATS] Saved to {path}")
    return path


def load_global_stats(cache_dir, tag: str = "global"):
    import json
    from pathlib import Path

    path = Path(cache_dir) / f"{tag}_norm_stats.json"
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def sam_mask(cube, reference_spectrum, threhold_radians=0.1):
    # cube : [H,W,B]
    # reference: [B,]
    hsi_norm = cube / (np.linalg.norm(cube, axis=-1, keepdims=True) + 1e-10)
    ref_norm = reference_spectrum / (
        np.linalg.norm(reference_spectrum, axis=-1, keepdims=True) + 1e-10
    )
    cos_theta = np.dot(hsi_norm, ref_norm)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    spectral_angle = np.arccos(cos_theta)

    foreground_mask = spectral_angle < threhold_radians
    return foreground_mask


def luminance_normalization(x: np.ndarray):
    # x [H,W,21]

    B = (
        np.linalg.norm(x, axis=2, keepdims=True) + 1e-8
    )  # [H,W] Scalars for each pixels L2 Norm
    return x / B


def snv_transformation(x: np.ndarray):
    # X [H,W,21]

    mean_spectra = np.mean(x, axis=2, keepdims=True)
    std_spectra = np.std(x, axis=2, ddof=1, keepdims=True)

    svn = (x - mean_spectra) / (std_spectra + 1e-8)
    return svn


def histogram_intensity(x: np.ndarray, save_path, view_name, mask=None):
    # x shape H,W,B
    # mask shape H,W,1
    os.makedirs(f"{save_path}", exist_ok=True)
    save_path = f"{save_path}/{view_name}.png"
    if mask is not None:
        print(f"Total Pixel before mask {x.flatten().size}")
        bool_mask = np.squeeze(mask).astype(bool)
        flat_cube = (x[bool_mask]).flatten()
        print(f"Total Pixel after mask {flat_cube.size}")
    else:
        flat_cube = x.flatten()

    mean_val = np.mean(flat_cube)
    std_val = np.std(flat_cube)
    min_val = np.min(flat_cube)
    max_val = np.max(flat_cube)
    pct_above_one = (np.sum(flat_cube > 1.0) / flat_cube.size) * 100

    plt.figure(figsize=(10, 5))
    plt.hist(flat_cube, bins=100, color="skyblue", edgecolor="black", alpha=0.7)
    plt.axvline(
        mean_val,
        color="red",
        linestyle="dashed",
        linewidth=1.5,
        label=f"Mean: {mean_val:.3f}",
    )
    if max_val > 1.0:
        plt.axvline(
            1.0,
            color="orange",
            linestyle="-.",
            linewidth=1.5,
            label=f"Limit (1.0): {pct_above_one:.1f}",
        )

    stats_text = (
        f"Min: {min_val:.3f}\n"
        f"Max: {max_val:.3f}\n"
        f"Mean: {mean_val:.3f}\n"
        f"Std Dev: {std_val:.3f}\n"
        f"99.95 Pixel Value {np.percentile(flat_cube, 99.95):.3f}"
    )

    ax = plt.gca()
    plt.text(
        0.95,
        0.85,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", alpha=0.8, edgecolor="gray"
        ),
    )

    if flat_cube.size > 100000:
        plt.ylabel("Frequency (Log Scale)")
        plt.yscale("log")
    else:
        plt.ylabel("Frequency")

    plt.title("Pixel Value Distribution Histogram")
    plt.xlabel("Pixel Value")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(save_path, dpi=300, format="png", bbox_inches="tight")
    plt.close()


def diagnose_high_intensity(
    x: np.ndarray, save_path, view_name, threshold: float = 7.1
):
    """
    x: your hyperspectral image view of shape [H, W, Channels]
    threshold: the 99.95th percentile value from your histogram
    """
    os.makedirs(f"{save_path}", exist_ok=True)
    save_path = f"{save_path}/{view_name}"
    # 1. Convert hyperspectral to a single grayscale intensity map for easy visualization
    # We take the mean across channels or use the L2 norm (luminance)
    luminance = np.linalg.norm(np.maximum(x, 0), axis=2)

    # 2. Create a binary mask of the extreme pixels
    high_value_mask = luminance > threshold

    # Calculate exactly how many pixels are causing the spike
    outlier_count = np.sum(high_value_mask)
    total_pixels = x.shape[0] * x.shape[1]
    percentage = (outlier_count / total_pixels) * 100
    print(
        f"Number of pixels above {threshold}: {outlier_count} ({percentage:.4f}% of the image)"
    )

    # 3. Plot 1: The Mask (Where are they?)
    plt.figure(figsize=(10, 5))
    plt.imshow(high_value_mask, cmap="gray")
    plt.title(f"Spatial Map of Pixels > {threshold} (White dots are the outliers)")
    plt.axis("off")
    plt.savefig(f"{save_path}_outlier_location_mask.png", bbox_inches="tight")
    plt.close()

    # 4. Plot 2: Isolated Outlier Values
    # Keeps the outlier values intact, turns everything else black
    isolated_outliers = np.zeros_like(luminance)
    isolated_outliers[high_value_mask] = luminance[high_value_mask]

    plt.figure(figsize=(10, 5))
    plt.imshow(isolated_outliers, cmap="hot")
    plt.colorbar(label="Pixel Intensity")
    plt.title("Intensity Heatmap of Outliers")
    plt.axis("off")
    plt.savefig(f"{save_path}_outlier_intensity_heatmap.png", bbox_inches="tight")
    plt.close()


def log_normalization(x: np.ndarray):
    # 1. Clear the negative sensor noise (-0.117)
    x_clean = np.maximum(x, 0.0)

    # 2. Compress the pinpoint highlight safely
    x_log = np.log1p(x_clean)

    # 3. Scale the max log value to 1.0
    return x_log / np.max(x_log)


def read_exr_as_np(filename, verbose=True):
    """
    Returns
    -------
    image : ndarray (H, W, C)
        C corresponds to the channels stored in the EXR
        (typically S0, S1, S2, S3).
    """

    if verbose:
        print(f"\n--- Loading File: {filename} ---")
    exr = OpenEXR.InputFile(str(filename))

    header = exr.header()
    channels = sorted(header["channels"].keys())

    if verbose:
        print(f"[INFO] Found {len(channels)} channels: {channels}")

    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    if verbose:
        print(f"[INFO] Resolution from DataWindow: {width}x{height} (WxH)")

    image = np.empty((height, width, len(channels)), dtype=np.float32)

    for i, ch in enumerate(channels):
        pixel_type = header["channels"][ch].type
        buffer = exr.channel(ch, pixel_type)

        if pixel_type == Imath.PixelType(Imath.PixelType.HALF):
            dtype = np.float16
            type_str = "FLOAT16 (HALF)"
        else:
            dtype = np.float32
            type_str = "FLOAT32"

        channel_data = np.frombuffer(buffer, dtype=dtype).reshape(height, width)
        image[:, :, i] = channel_data
        if verbose:
            print(
                f"  -> Channel '{ch}' ({type_str}) | Min: {channel_data.min():.4f} | Max: {channel_data.max():.4f}"
            )

    return image


def exr_sample_to_cube_real(view_folder: str):
    """
    Parameters
    ----------
    view_folder
        View Folder
    filename
        Example: (450 - 650).exr

    Returns
    -------
    cube : ndarray (H, W, Bands)
    """
    view_folder = Path(view_folder)
    wavelengths = sorted(
        [d.stem for d in view_folder.iterdir() if d.is_file() and d.suffix == ".exr"],
        key=int,
    )

    bands = []

    for wl in wavelengths:
        exr_path = view_folder / f"{wl}.exr"

        stokes = read_exr_as_np(exr_path)

        s0 = stokes[:, :, 0]

        bands.append(s0)

    cube = np.stack(bands, axis=-1)  # (H, W, Bands)

    return cube


def exr_sample_to_cube_synthetic(root_path, split, view_name):
    """
    Parameters
    ----------
    Root Path
        root_path/
            wavelengths/...
                split/
                    view_name.exr
    Returns
    -------
    cube : ndarray (H, W, Bands)
    """
    root_path = Path(root_path)

    wavelengths = sorted(
        [d.stem for d in root_path.iterdir() if d.is_dir()],
        key=int,
    )

    bands = []
    for wl in wavelengths:
        exr_path = root_path / wl / split / view_name

        stokes = read_exr_as_np(exr_path)

        s0 = stokes[:, :, 0]

        bands.append(s0)

    cube = np.stack(bands, axis=-1)  # (H, W, Bands)

    return cube


def save_cube_npy(cube, output_path, view_name):
    """
    Clips to [0,1] before saving.

    Input shape:
        (H, W, Bands)

    Output shape:
        (H, W, Bands)
    """
    os.makedirs(output_path, exist_ok=True)

    cube = np.clip(cube, 0.0, 1.0).astype(np.float32)
    print(
        f"Saving {output_path}/{view_name}.exr  -> {cube.shape} min={cube.min():.4f} max={cube.max():.4f}"
    )
    np.save(f"{output_path}/{view_name}", cube)


def save_masks(mask, output_path, view_name):
    """
    Saves a 2D boolean mask as a grayscale PNG image (0 and 255).

    Input shape:
        (H, W) or (H, W, 1)
    """
    os.makedirs(output_path, exist_ok=True)

    # If the mask has a 3rd dimension (H, W, 1), squeeze it down to 2D (H, W)
    if mask.ndim == 3:
        mask = mask.squeeze(-1)

    # Convert boolean True/False to uint8 255/0 for standard image saving
    mask_img = (mask * 255).astype(np.uint8)

    file_path = os.path.join(output_path, f"{view_name}_mask.png")
    print(
        f"Saving Mask {file_path} -> {mask_img.shape} min={mask_img.min()} max={mask_img.max()}"
    )

    cv2.imwrite(file_path, mask_img)


def load_mask(root_path, split, idx):
    root_path = Path(root_path)
    mask_path = root_path / split
    view_names = sorted([f.stem for f in mask_path.glob("*.png")])
    image_path = mask_path / f"{view_names[idx]}.png"

    mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask_bool = mask > 127
    return mask_bool


def save_rgb(rgb_float, output_path, view_name):
    """
    Converts a normalized [0, 1] RGB float array to an 8-bit image
    and saves it to disk.

    Parameters
    ----------
    rgb_float : ndarray (H, W, 3)
        The RGB image floating point array normalized to.
    output_path : Path or str
        Destination file path (e.g., image.png).
    """
    os.makedirs(output_path, exist_ok=True)

    # 1. Ensure values are safely capped between 0 and 1 to prevent rollover distortion
    rgb_clipped = np.clip(rgb_float, 0.0, 1.0)

    # 2. Scale up to 8-bit color space
    rgb_8bit = (rgb_clipped * 255.0).astype(np.uint8)

    # 3. Save directly using PIL
    img = Image.fromarray(rgb_8bit)
    print(f"Saved RGB Render -> {output_path}/{view_name} cd| Shape: {rgb_8bit.shape}")
    img.save(str(f"{output_path}/{view_name}.png"))


def load_synthetic_dataset(root_path, sample_per_split=None):

    root_path = Path(root_path)
    splits = ["train", "val", "test"]

    wavelengths = sorted(
        [d.stem for d in root_path.iterdir() if d.is_dir()],
        key=int,
    )

    dataset_cubes = {}

    for split in splits:
        folder_path = root_path / wavelengths[0] / split
        if not folder_path.exists():
            dataset_cubes[split] = {"cubes": np.array([]), "view_names": []}
            continue
        view_names = sorted(
            [f.stem for f in folder_path.glob("*.exr")],
            key=lambda x: int(x.split("_")[-1]),
        )
        print(view_names)
        if sample_per_split is not None:
            print(f"Sample per split is {sample_per_split}")
            view_names = view_names[:sample_per_split]
        split_cubes = []
        for view_name in view_names:
            cube = exr_sample_to_cube_synthetic(root_path, split, f"{view_name}.exr")
            split_cubes.append(cube)
        dataset_cubes[split] = {
            "cubes": np.stack(split_cubes, axis=0) if split_cubes else np.array([]),
            "view_names": view_names,
        }

        print(f"Dataset {split}: {len(dataset_cubes[split])}")

    return dataset_cubes


def load_real_dataset(root_dir, samples=5):
    root = Path(root_dir)
    data_cube = []

    views = sorted([(d.name).split("_")[-1] for d in root.iterdir() if d.is_dir()])
    views_selected = np.random.choice(views, size=samples, replace=False)

    for view in views_selected:
        view_folder = root / f"view_{view}"
        cube = exr_sample_to_cube_real(view_folder)
        data_cube.append(cube)
    stacked_cubes = np.stack(data_cube, axis=0)
    return stacked_cubes


def stream_view_names_synthetic(
    root_path: str, split: str, sample_per_split: int = None
):
    root_path = Path(root_path)
    """Discovers view names dynamically without loading any actual image data."""
    wavelengths = sorted([d.stem for d in root_path.iterdir() if d.is_dir()], key=int)
    if not wavelengths:
        return []

    folder_path = root_path / wavelengths[0] / split
    if not folder_path.exists():
        return []

    view_names = sorted(
        [f.stem for f in folder_path.glob("*.exr")],
        key=lambda x: int(x.split("_")[-1]),
    )

    if sample_per_split is not None:
        view_names = view_names[:sample_per_split]

    return view_names


def stream_view_names_real(root_path: str, sample_per_split: int | None = None):
    root_path = Path(root_path)
    views_selected = [d.name for d in root_path.iterdir() if d.is_dir()]
    if sample_per_split is not None:
        views_selected = np.random.choice(
            views_selected, size=sample_per_split, replace=False
        )
    return views_selected


def diagnostic_compare_normalizations(
    x: np.ndarray,
    save_path: str,
    view_name: str,
    percentile: float = 99.9,
    global_stats: dict | None = None,
    global_stats_per_band: dict | None = None,
):
    """
    Renders every normalization side-by-side (image / histogram / saturation)
    so you can visually decide which one to use. Pass precomputed
    global_stats / global_stats_per_band (from compute_global_stats) to
    also compare the dataset-wide scale that will actually be used in training.
    """
    os.makedirs(save_path, exist_ok=True)

    methods = {}
    methods["Raw (Pre-Norm)"] = x
    methods["Clip (0, 1)"] = np.clip(x, 0.0, 1.0)
    methods["Per-Image (raw)"] = normalize_per_image(x, percentile=None)
    methods[f"Per-Image ({percentile}th)"] = normalize_per_image(
        x, percentile=percentile
    )
    methods["Per-Band (raw)"] = normalize_per_band(x, percentile=None)
    methods["Logarithmic"] = log_normalization(x)

    if global_stats is not None:
        methods["Global (dataset)"] = normalize_min_max_global(x, global_stats)
    if global_stats_per_band is not None:
        methods["Global per-band"] = normalize_min_max_global(x, global_stats_per_band)

    n = len(methods)
    fig, axes = plt.subplots(3, n, figsize=(5 * n, 12), squeeze=False)
    fig.suptitle(
        f"Normalization Diagnostics: {view_name}", fontsize=16, fontweight="bold"
    )

    for i, (name, norm_cube) in enumerate(methods.items()):
        # Per-pixel MAX across bands (NOT the L2 norm — the old code's L2
        # norm over 21 bands inflated "saturation" to 30-90% spuriously).
        luminance = np.max(np.maximum(norm_cube, 0), axis=-1)
        flat_vals = norm_cube.flatten()

        ax_img = axes[0, i]
        im = ax_img.imshow(luminance, cmap="gray")
        ax_img.set_title(name, fontsize=11, fontweight="bold")
        ax_img.axis("off")
        fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04)

        ax_hist = axes[1, i]
        ax_hist.hist(flat_vals, bins=100, color="skyblue", edgecolor="black", alpha=0.7)
        mean_val = np.mean(flat_vals)
        ax_hist.axvline(
            mean_val,
            color="red",
            linestyle="dashed",
            linewidth=1.5,
            label=f"Mean: {mean_val:.3f}",
        )

        if name == "Raw (Pre-Norm)":
            for p, color in [(90, "orange"), (95, "purple"), (99, "green")]:
                pv = np.percentile(flat_vals, p)
                cnt = int(np.sum(flat_vals >= pv))
                ax_hist.axvline(
                    pv,
                    color=color,
                    linestyle="dotted",
                    linewidth=1.5,
                    label=f"{p}th: {pv:.2f} ({cnt} px)",
                )

        ax_hist.set_yscale("log")
        ax_hist.set_title("Pixel Distribution (Log)")
        ax_hist.legend(fontsize=8)

        ax_heat = axes[2, i]
        sat_threshold = 1.0 if name == "Raw (Pre-Norm)" else 0.99
        saturation_mask = (luminance >= sat_threshold).astype(float)
        pct_saturated = (np.sum(saturation_mask) / luminance.size) * 100
        ax_heat.imshow(saturation_mask, cmap="hot")
        ax_heat.set_title(f"Saturated (>= {sat_threshold}): {pct_saturated:.3f}%")
        ax_heat.axis("off")

    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    out_file = os.path.join(save_path, f"{view_name}_norm_diagnostic.png")
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved diagnostic comparison to {out_file}")


def get_next_npy_dir(scene_root: Path, scene_name: str, extension: str) -> Path:
    # Initialize to -1 so if no folders exist, the first one becomes 0
    # (or change to 0 if you want the first folder to be 1)
    max_num = -1

    # Prefix we are looking for, e.g., "ajar_npy_"
    prefix = f"{scene_name}_{extension}_"

    # Check if the parent directory exists before iterating
    if scene_root.exists():
        # Iterate through all items in the directory
        for item in scene_root.iterdir():
            # Filter for directories that start with our exact prefix
            if item.is_dir() and item.name.startswith(prefix):
                # Extract the string part right after the prefix
                suffix = item.name[len(prefix) :]

                # Verify it's a valid number before converting
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))

    # Calculate the next number and construct the final path
    next_num = max_num + 1
    new_dir_name = f"{scene_name}_{extension}_{next_num}"

    return scene_root / new_dir_name
