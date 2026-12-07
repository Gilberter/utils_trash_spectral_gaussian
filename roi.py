from pathlib import Path

import cv2
import numpy as np

from utils_color import spectrum_to_rgb

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path("/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar_rgb")

NPY_DIR = Path("/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_11")

# ------------------------------------------------------------
# Processed hyperspectral cubes
# ------------------------------------------------------------

OUTPUT_DIR = Path("/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_11_roi")

# ------------------------------------------------------------
# RGB visualization of processed cubes
# ------------------------------------------------------------

RGB_OUTPUT_DIR = Path(
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_11_roi_rgb"
)

# ------------------------------------------------------------
# Average spectral signatures
# ------------------------------------------------------------

SIGNATURE_OUTPUT_DIR = Path(
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_11_roi_signatures"
)

MATERIALS = [
    "gold",
    "silver",
    "matte",
]


# ============================================================
# OPTIONS
# ============================================================

# Keep pixels outside all kettle masks unchanged.
PRESERVE_BACKGROUND = True

# Output dtype for processed hyperspectral cubes.
OUTPUT_DTYPE = np.float32

# Save the tracked masks used for the combined ROI.
SAVE_MASKS = False

# Save average signatures.
SAVE_SIGNATURES = True

# Save RGB visualization.
SAVE_RGB = True


# ============================================================
# MASK UTILITIES
# ============================================================


def load_mask(mask_path):
    """
    Load a binary tracked mask.

    Returns
    -------
    mask : np.ndarray
        H x W binary mask with values {0, 1}.
    """

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Could not read mask:\n{mask_path}")

    return (mask > 127).astype(np.uint8)


def resize_mask_if_needed(mask, height, width):
    """
    Resize a binary mask to match the spectral cube.

    Nearest-neighbor interpolation is used to preserve
    the binary nature of the mask.
    """

    mask_height, mask_width = mask.shape

    if mask_height == height and mask_width == width:
        return mask

    print("       [WARNING] Mask/cube size mismatch:")

    print(f"       cube: {(height, width)}")

    print(f"       mask: {(mask_height, mask_width)}")

    resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    return (resized_mask > 0).astype(np.uint8)


# ============================================================
# SPECTRAL CUBE VALIDATION
# ============================================================


def validate_spectral_cube(spectral_cube, frame_name):
    """
    Validate that the cube has shape H x W x B.
    """

    if spectral_cube.ndim != 3:
        raise ValueError(
            f"Expected H x W x B cube for {frame_name}, got {spectral_cube.shape}"
        )

    height, width, bands = spectral_cube.shape

    if bands < 1:
        raise ValueError(f"Invalid number of spectral bands for {frame_name}: {bands}")

    return height, width, bands


# ============================================================
# AVERAGE SPECTRAL SIGNATURE
# ============================================================


def compute_average_spectral_signature(spectral_cube, mask):
    """
    Compute the average spectral signature of one kettle.

    Parameters
    ----------
    spectral_cube : np.ndarray
        H x W x B

    mask : np.ndarray
        H x W

    Returns
    -------
    average_signature : np.ndarray
        B-dimensional spectral signature.
    """

    if spectral_cube.shape[:2] != mask.shape:
        raise ValueError("Cube and mask spatial dimensions do not match.")

    kettle_pixels = spectral_cube[mask > 0]

    if kettle_pixels.shape[0] == 0:
        raise ValueError("Cannot compute spectral signature: mask is empty.")

    # N_pixels x B
    #
    # Mean over pixels.
    #
    # Result:
    #
    # B
    average_signature = np.mean(kettle_pixels, axis=0, dtype=np.float64)

    return average_signature


# ============================================================
# REPLACE ONE KETTLE WITH ITS AVERAGE SPECTRUM
# ============================================================


def replace_kettle_with_signature(processed_cube, mask, average_signature):
    """
    Replace all pixels belonging to one kettle with
    its average spectral signature.
    """

    bands = processed_cube.shape[-1]

    if average_signature.shape != (bands,):
        raise ValueError(
            f"Signature shape {average_signature.shape} "
            f"does not match cube bands={bands}"
        )

    processed_cube[mask > 0] = average_signature.astype(OUTPUT_DTYPE)


# ============================================================
# RGB CONVERSION
# ============================================================


def cube_to_rgb(spectral_cube):
    """
    Convert an H x W x B spectral cube to RGB using
    the user's spectrum_to_rgb function.

    The complete cube is passed directly.
    """

    rgb = spectrum_to_rgb(spectral_cube, start=450, end=650, bands=21, apply_gamma=True)

    return rgb


def save_rgb_image(spectral_cube, output_path):
    """
    Convert the processed spectral cube to RGB
    and save it as PNG.
    """

    rgb = cube_to_rgb(spectral_cube)

    rgb = np.asarray(rgb)

    # --------------------------------------------------------
    # Handle floating point RGB
    # --------------------------------------------------------

    if np.issubdtype(rgb.dtype, np.floating):
        # If RGB is in [0, 1]
        if np.nanmin(rgb) >= 0.0 and np.nanmax(rgb) <= 1.0:
            rgb = rgb * 255.0

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # spectrum_to_rgb normally returns RGB.
    # OpenCV expects BGR when writing.
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), rgb_bgr)


# ============================================================
# GET MASKS FOR ONE VIEW
# ============================================================


def get_kettle_masks(frame_name, height, width):
    """
    Load the three kettle masks for one view.

    Returns
    -------
    masks : dict
        {
            "gold": H x W,
            "silver": H x W,
            "matte": H x W
        }
    """

    masks = {}

    for material in MATERIALS:
        mask_path = INPUT_DIR / f"{material}_tracked_masks" / f"{frame_name}_mask.png"

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {material}:\n{mask_path}")

        mask = load_mask(mask_path)

        mask = resize_mask_if_needed(mask, height, width)

        masks[material] = mask

    return masks


# ============================================================
# CHECK MASK OVERLAP
# ============================================================


def check_mask_overlap(masks, frame_name):
    """
    Check whether kettle masks overlap.

    Gold, silver and matte should normally be disjoint.
    """

    gold = masks["gold"] > 0
    silver = masks["silver"] > 0
    matte = masks["matte"] > 0

    overlap_gold_silver = gold & silver

    overlap_gold_matte = gold & matte

    overlap_silver_matte = silver & matte

    total_overlap = overlap_gold_silver | overlap_gold_matte | overlap_silver_matte

    if np.any(total_overlap):
        print(f"       [WARNING] Mask overlap detected in {frame_name}")

        print(f"       gold/silver: {np.count_nonzero(overlap_gold_silver):,}")

        print(f"       gold/matte: {np.count_nonzero(overlap_gold_matte):,}")

        print(f"       silver/matte: {np.count_nonzero(overlap_silver_matte):,}")

        return False

    return True


# ============================================================
# PROCESS ONE FRAME
# ============================================================


def process_frame(
    npy_file,
    split,
    output_cube_file,
    rgb_output_file,
    signature_output_dir,
    mask_output_dir=None,
):
    """
    Process one view containing all three kettles.

    Input:
        H x W x B

    Output:
        H x W x B

    All three kettle ROIs are processed inside the
    same output cube.
    """

    frame_name = npy_file.stem

    print()
    print(f"  Processing {split}/{frame_name}")

    # --------------------------------------------------------
    # Load spectral cube
    # --------------------------------------------------------

    spectral_cube = np.load(str(npy_file))

    height, width, bands = validate_spectral_cube(spectral_cube, frame_name)

    print(f"       cube: {height} x {width} x {bands}")

    if bands != 21:
        print(f"       [WARNING] Expected 21 bands, got {bands}")

    # --------------------------------------------------------
    # Load ALL kettle masks
    # --------------------------------------------------------

    masks = get_kettle_masks(frame_name, height, width)

    # --------------------------------------------------------
    # Check overlap
    # --------------------------------------------------------

    check_mask_overlap(masks, frame_name)

    # --------------------------------------------------------
    # Create output cube
    # --------------------------------------------------------

    if PRESERVE_BACKGROUND:
        processed_cube = spectral_cube.astype(OUTPUT_DTYPE, copy=True)

    else:
        processed_cube = np.zeros(spectral_cube.shape, dtype=OUTPUT_DTYPE)

    # --------------------------------------------------------
    # Process each kettle
    # --------------------------------------------------------

    signatures = {}

    for material in MATERIALS:
        mask = masks[material]

        pixel_count = int(np.count_nonzero(mask))

        if pixel_count == 0:
            print(f"       [WARNING] {material}: empty mask")

            continue

        print(f"       {material}: {pixel_count:,} pixels")

        # ----------------------------------------------------
        # Compute average spectrum
        # ----------------------------------------------------

        average_signature = compute_average_spectral_signature(spectral_cube, mask)

        signatures[material] = average_signature

        print(f"       {material} signature:")

        print(f"       {average_signature}")

        # ----------------------------------------------------
        # Replace kettle pixels
        # ----------------------------------------------------

        replace_kettle_with_signature(
            processed_cube=processed_cube,
            mask=mask,
            average_signature=average_signature,
        )

        # ----------------------------------------------------
        # Save signature
        # ----------------------------------------------------

        if SAVE_SIGNATURES:
            material_signature_dir = signature_output_dir / material / split

            material_signature_dir.mkdir(parents=True, exist_ok=True)

            signature_file = material_signature_dir / f"{frame_name}.npy"

            np.save(str(signature_file), average_signature.astype(OUTPUT_DTYPE))

    # --------------------------------------------------------
    # Verify output shape
    # --------------------------------------------------------

    if processed_cube.shape != spectral_cube.shape:
        raise RuntimeError(
            f"Shape changed for {frame_name}: "
            f"{spectral_cube.shape} -> "
            f"{processed_cube.shape}"
        )

    # --------------------------------------------------------
    # Save processed HSI cube
    # --------------------------------------------------------

    output_cube_file.parent.mkdir(parents=True, exist_ok=True)

    np.save(str(output_cube_file), processed_cube)

    print(f"       saved cube: {output_cube_file}")

    # --------------------------------------------------------
    # Save RGB visualization
    # --------------------------------------------------------

    if SAVE_RGB:
        save_rgb_image(processed_cube, rgb_output_file)

        print(f"       saved RGB: {rgb_output_file}")

    # --------------------------------------------------------
    # Optional: save combined masks
    # --------------------------------------------------------

    if SAVE_MASKS and mask_output_dir is not None:
        mask_output_dir.mkdir(parents=True, exist_ok=True)

        for material in MATERIALS:
            mask_path = mask_output_dir / f"{frame_name}_{material}_mask.png"

            cv2.imwrite(str(mask_path), masks[material] * 255)

    return signatures


# ============================================================
# PROCESS TRAIN / VAL
# ============================================================


def process_split(split):
    """
    Process all spectral cubes in one split.

    The output contains all three kettles in the
    same H x W x B cube.
    """

    input_split_dir = NPY_DIR / split

    output_split_dir = OUTPUT_DIR / split

    rgb_split_dir = RGB_OUTPUT_DIR / split

    mask_split_dir = OUTPUT_DIR / "masks" / split

    if not input_split_dir.exists():
        print(f"[WARNING] Missing split directory:\n{input_split_dir}")

        return

    output_split_dir.mkdir(parents=True, exist_ok=True)

    rgb_split_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Find all spectral cubes
    # --------------------------------------------------------

    npy_files = sorted(
        input_split_dir.glob("*.npy"),
        key=lambda p: (
            int(p.stem.replace("r_", "")) if p.stem.startswith("r_") else p.stem
        ),
    )

    print()
    print("=" * 80)
    print(f"PROCESSING {split.upper()}")
    print(f"Cubes: {len(npy_files)}")
    print("=" * 80)

    # --------------------------------------------------------
    # Process every view
    # --------------------------------------------------------

    processed = 0

    for index, npy_file in enumerate(npy_files):
        frame_name = npy_file.stem

        print()
        print(f"[{index + 1}/{len(npy_files)}] {frame_name}")

        output_cube_file = output_split_dir / f"{frame_name}.npy"

        rgb_output_file = rgb_split_dir / f"{frame_name}.png"

        try:
            process_frame(
                npy_file=npy_file,
                split=split,
                output_cube_file=output_cube_file,
                rgb_output_file=rgb_output_file,
                signature_output_dir=SIGNATURE_OUTPUT_DIR,
                mask_output_dir=(mask_split_dir if SAVE_MASKS else None),
            )

            processed += 1

        except Exception as e:
            print(f"       [ERROR] {frame_name}: {e}")

    print()
    print(f"{split.upper()} COMPLETE: {processed}/{len(npy_files)}")


# ============================================================
# MAIN
# ============================================================


def process_all_views():

    print()
    print("=" * 80)
    print("HYPERSPECTRAL KETTLE ROI PROCESSING")
    print("=" * 80)

    print(f"Input cubes:\n{NPY_DIR}")

    print(f"Output cubes:\n{OUTPUT_DIR}")

    print(f"RGB output:\n{RGB_OUTPUT_DIR}")

    print(f"Signatures:\n{SIGNATURE_OUTPUT_DIR}")

    print()
    print("Processing:")

    print("  - One output cube per view")

    print("  - Gold, silver and matte are processed inside the same cube")

    print("  - One average spectrum per kettle")

    print("  - Kettle pixels replaced by their average spectrum")

    print("  - Background preserved")

    print("  - RGB generated from complete processed H x W x B cube")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    RGB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    SIGNATURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    process_split("train")

    # --------------------------------------------------------
    # VAL
    # --------------------------------------------------------

    process_split("val")

    print()
    print("=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    process_all_views()
