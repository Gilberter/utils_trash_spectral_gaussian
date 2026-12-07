import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM3VideoPredictor

MODEL = "sam3.pt"
BASE_DIR = "ajar_rgb"
FPS = 30
DEVICE = "cuda:0"
IMG_SIZE = 640

CONF = 0.7

KETTLES = [
    "gold",
    "silver",
    "matte",
]

# ============================================================
# MATERIAL DESCRIPTIONS
# ============================================================
#
# NOTE:
# The current tracking method is initialized primarily from
# the MANUAL MASK / BOUNDING BOX.
#
# These descriptions are useful metadata and can be used if
# the installed SAM3 API supports text prompts, but the code
# below does NOT pretend that a string description is being
# passed to SAM3 when the API call is using only bboxes.
# ============================================================

MATERIAL_DESCRIPTIONS = {
    "gold": "gold reflective kettle",
    "silver": "silver reflective kettle",
    "matte": "white matte kettle",
}

# ============================================================
# COLORS FOR VISUALIZATION
# ============================================================

COLORS = {
    "gold": (0, 215, 255),  # BGR yellow/gold
    "silver": (192, 192, 192),  # BGR gray
    "matte": (255, 255, 255),  # BGR white
}


def get_ordered_frames(base_dir):
    """
    Collect all RGB frames from train/ and val/.

    The images are treated as ONE continuous temporal sequence.

    Example:

        train/r_1.png
        train/r_2.png
        ...
        val/r_0.png
        val/r_8.png
        ...

    are sorted numerically as:

        r_0
        r_1
        r_2
        ...
        r_53
    """

    train_dir = os.path.join(base_dir, "train")
    val_dir = os.path.join(base_dir, "val")

    frames = []

    frames.extend(glob.glob(os.path.join(train_dir, "*.png")))

    frames.extend(glob.glob(os.path.join(val_dir, "*.png")))

    # --------------------------------------------------------
    # Remove mask files
    # --------------------------------------------------------

    frames = [path for path in frames if "_mask" not in os.path.basename(path)]

    # --------------------------------------------------------
    # Extract r_X number
    # --------------------------------------------------------

    def frame_number(path):

        filename = os.path.basename(path)

        # Expected:
        # r_0.png
        # r_10.png

        stem = os.path.splitext(filename)[0]

        if not stem.startswith("r_"):
            raise ValueError(f"Unexpected frame filename: {filename}")

        return int(stem.replace("r_", ""))

    frames.sort(key=frame_number)

    return frames


# ============================================================
# VALIDATE FRAME SEQUENCE
# ============================================================


def validate_frames(frames):

    if not frames:
        raise RuntimeError("No RGB frames were found.")

    print()
    print("=" * 70)
    print("FRAME SEQUENCE")
    print("=" * 70)

    print(f"Number of frames: {len(frames)}")

    print(f"First frame: {os.path.basename(frames[0])}")

    print(f"Last frame:  {os.path.basename(frames[-1])}")

    # --------------------------------------------------------
    # Check dimensions
    # --------------------------------------------------------

    first = cv2.imread(frames[0])

    if first is None:
        raise RuntimeError(f"Could not read {frames[0]}")

    h, w = first.shape[:2]

    print(f"Resolution: {w} x {h}")

    for path in frames:
        image = cv2.imread(path)

        if image is None:
            raise RuntimeError(f"Could not read frame: {path}")

        if image.shape[:2] != (h, w):
            raise RuntimeError(
                f"Frame size mismatch:\n"
                f"Expected: {(h, w)}\n"
                f"Found:    {image.shape[:2]}\n"
                f"Frame:    {path}"
            )

    print("All frame dimensions are valid.")


# ============================================================
# CREATE TEMPORARY VIDEO
# ============================================================


def create_temp_video(ordered_frames, output_path, fps=30):
    """
    Creates a temporary video containing the complete
    train + val sequence.

    IMPORTANT:

    train and val are NOT treated as separate videos.

    They are reconstructed into one temporal sequence:

        r_0
        r_1
        r_2
        ...
        r_53
    """

    if not ordered_frames:
        raise RuntimeError("No frames available.")

    first = cv2.imread(ordered_frames[0])

    if first is None:
        raise RuntimeError("Could not read first frame.")

    height, width = first.shape[:2]

    # --------------------------------------------------------
    # MP4 writer
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer:\n{output_path}")

    # --------------------------------------------------------
    # Write frames
    # --------------------------------------------------------

    for i, frame_path in enumerate(ordered_frames):
        frame = cv2.imread(frame_path)

        if frame is None:
            writer.release()

            raise RuntimeError(f"Could not read:\n{frame_path}")

        writer.write(frame)

        if i % 10 == 0:
            print(f"  Writing video: {i + 1}/{len(ordered_frames)}")

    writer.release()

    print(f"Temporary video created:\n{output_path}")


# ============================================================
# READ MANUAL MASK
# ============================================================


def read_manual_mask(mask_path, expected_shape):
    """
    Reads the manually created r_0 mask.

    Returns:
        binary mask uint8 {0,255}
    """

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise RuntimeError(f"Could not read manual mask:\n{mask_path}")

    expected_h, expected_w = expected_shape

    if mask.shape != (expected_h, expected_w):
        raise RuntimeError(
            f"Manual mask size does not match "
            f"RGB frame.\n\n"
            f"Mask: {mask.shape}\n"
            f"RGB:  {(expected_h, expected_w)}\n"
            f"File: {mask_path}"
        )

    binary_mask = (mask > 127).astype(np.uint8) * 255

    if not np.any(binary_mask):
        raise RuntimeError(f"Manual mask is empty:\n{mask_path}")

    return binary_mask


# ============================================================
# MASK → BOUNDING BOX
# ============================================================


def mask_to_bbox(mask):

    rows, cols = np.where(mask > 127)

    if len(rows) == 0:
        return None

    x_min = int(np.min(cols))

    y_min = int(np.min(rows))

    x_max = int(np.max(cols))

    y_max = int(np.max(rows))

    return [
        x_min,
        y_min,
        x_max,
        y_max,
    ]


# ============================================================
# SAVE MANUAL MASK
# ============================================================


def save_initial_mask(manual_mask, output_path):

    cv2.imwrite(output_path, manual_mask)


# ============================================================
# CREATE VISUALIZATION
# ============================================================


def create_initial_visualization(rgb, mask, material, output_path):
    """
    Saves a visualization of the manual r_0 mask.

    Useful to verify that the initial prompt is correct
    BEFORE running SAM3 tracking.
    """

    color = COLORS[material]

    mask_bool = mask > 127

    overlay = rgb.copy()

    color_layer = np.zeros_like(rgb)

    color_layer[mask_bool] = color

    overlay[mask_bool] = cv2.addWeighted(
        rgb[mask_bool], 0.55, color_layer[mask_bool], 0.45, 0
    )

    # Bounding box

    bbox = mask_to_bbox(mask)

    if bbox is not None:
        x1, y1, x2, y2 = bbox

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)

    # Label

    label = MATERIAL_DESCRIPTIONS[material]

    cv2.rectangle(overlay, (0, 0), (500, 60), (0, 0, 0), -1)

    cv2.putText(
        overlay,
        label.upper(),
        (15, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(output_path, overlay)


# ============================================================
# CREATE PREDICTOR
# ============================================================


def create_predictor():

    overrides = {
        "conf": CONF,
        "task": "segment",
        "mode": "predict",
        "imgsz": IMG_SIZE,
        "model": MODEL,
        "tracker": "botsort.yaml",
        "device": DEVICE,
        "half": True,
        "save": False,
    }

    return SAM3VideoPredictor(overrides=overrides)


# ============================================================
# TRACK ONE MATERIAL
# ============================================================


def track_material(material, ordered_frames, temp_video_path):
    """
    Track one kettle independently.

    Initialization:

        material/r_0_mask.png

    The manual segmentation is used to obtain
    the initial bounding box.

    Tracking then continues through the complete
    train + val sequence.
    """

    print()
    print("=" * 70)
    print(f"TRACKING: {material.upper()}")
    print(f"Description: {MATERIAL_DESCRIPTIONS[material]}")
    print("=" * 70)

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    manual_mask_path = os.path.join(BASE_DIR, material, "r_0_mask.png")

    output_dir = os.path.join(BASE_DIR, f"{material}_tracked_masks")

    os.makedirs(output_dir, exist_ok=True)

    # --------------------------------------------------------
    # Read first RGB frame
    # --------------------------------------------------------

    first_rgb = cv2.imread(ordered_frames[0])

    if first_rgb is None:
        raise RuntimeError("Could not read first RGB frame.")

    h, w = first_rgb.shape[:2]

    # --------------------------------------------------------
    # Read MANUAL MASK
    # --------------------------------------------------------

    manual_mask = read_manual_mask(manual_mask_path, (h, w))

    # --------------------------------------------------------
    # Get bounding box
    # --------------------------------------------------------

    bbox = mask_to_bbox(manual_mask)

    if bbox is None:
        raise RuntimeError(f"Manual mask for {material} is empty.")

    print(f"Manual mask: {manual_mask_path}")

    print(f"Initial bbox: {bbox}")

    # --------------------------------------------------------
    # Save exact manual r_0 mask
    # --------------------------------------------------------

    r0_output = os.path.join(output_dir, "r_0_mask.png")

    save_initial_mask(manual_mask, r0_output)

    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    inspection_dir = os.path.join(BASE_DIR, "initial_prompt_inspection")

    os.makedirs(inspection_dir, exist_ok=True)

    visualization_path = os.path.join(inspection_dir, f"{material}_r_0_prompt.png")

    create_initial_visualization(first_rgb, manual_mask, material, visualization_path)

    print(f"Initial prompt visualization: {visualization_path}")

    # ========================================================
    # IMPORTANT:
    #
    # CREATE A NEW PREDICTOR FOR EACH MATERIAL
    #
    # This avoids carrying tracking state from:
    #
    # gold → silver → matte
    #
    # ========================================================

    predictor = create_predictor()

    # --------------------------------------------------------
    # Start video tracking
    # --------------------------------------------------------

    print("Starting SAM3 video tracking...")

    frame_stream = predictor(source=temp_video_path, bboxes=bbox, stream=True)

    # --------------------------------------------------------
    # Process results
    # --------------------------------------------------------

    for i, result in enumerate(frame_stream):
        if i >= len(ordered_frames):
            print("[WARNING] SAM returned more frames than expected.")

            break

        frame_path = ordered_frames[i]

        frame_name = os.path.basename(frame_path)

        mask_filename = os.path.splitext(frame_name)[0] + "_mask.png"

        output_path = os.path.join(output_dir, mask_filename)

        # ====================================================
        # FRAME 0
        # ====================================================
        #
        # ALWAYS preserve the manually created mask.
        #
        # This guarantees that our ground truth initialization
        # is not replaced by a SAM prediction.
        # ====================================================

        if i == 0:
            cv2.imwrite(output_path, manual_mask)

            print(f"[{i:03d}] {frame_name} -> MANUAL MASK")

            continue

        # ====================================================
        # SAM RESULT
        # ====================================================

        if result.masks is None:
            print(f"[{i:03d}] {frame_name} -> NO MASK")

            continue

        masks = result.masks.data

        if masks is None or len(masks) == 0:
            print(f"[{i:03d}] {frame_name} -> EMPTY MASK")

            continue

        # ----------------------------------------------------
        # Select first tracked mask
        # ----------------------------------------------------

        #
        # With a single-object prompt, SAM should normally
        # return the corresponding object as the first mask.
        #
        # We nevertheless validate that it contains pixels.
        #

        mask_data = masks[0].detach().cpu().numpy()

        binary_mask = (mask_data > 0.5).astype(np.uint8) * 255

        # ----------------------------------------------------
        # Validate mask
        # ----------------------------------------------------

        if not np.any(binary_mask):
            print(f"[{i:03d}] {frame_name} -> EMPTY PREDICTION")

            continue

        # ----------------------------------------------------
        # Ensure correct dimensions
        # ----------------------------------------------------

        if binary_mask.shape != (h, w):
            binary_mask = cv2.resize(
                binary_mask, (w, h), interpolation=cv2.INTER_NEAREST
            )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        success = cv2.imwrite(output_path, binary_mask)

        if not success:
            print(f"[{i:03d}] {frame_name} -> FAILED TO SAVE")

        else:
            area = int(np.count_nonzero(binary_mask))

            print(f"[{i:03d}] {frame_name} -> saved | area={area:,} px")

    print()
    print(f"Finished tracking {material.upper()}.")


# ============================================================
# CREATE COMBINED INSPECTION VIDEO
# ============================================================


def create_inspection_video(ordered_frames, output_path):
    """
    Creates a video showing:

        Original RGB
        +
        Gold / Silver / Matte masks

    This lets you visually inspect tracking over time.
    """

    print()
    print("=" * 70)
    print("CREATING TRACKING INSPECTION VIDEO")
    print("=" * 70)

    first = cv2.imread(ordered_frames[0])

    h, w = first.shape[:2]

    # --------------------------------------------------------
    # Four panels:
    #
    # 1. RGB
    # 2. Combined mask
    # 3. RGB + masks
    # 4. RGB × union mask
    # --------------------------------------------------------

    panel_width = w
    output_width = panel_width * 4

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(output_path, fourcc, FPS, (output_width, h))

    for i, frame_path in enumerate(ordered_frames):
        frame_name = os.path.basename(frame_path)

        rgb = cv2.imread(frame_path)

        combined_mask = np.zeros((h, w, 3), dtype=np.uint8)

        union_mask = np.zeros((h, w), dtype=np.uint8)

        # ----------------------------------------------------
        # Load all three masks
        # ----------------------------------------------------

        for material in KETTLES:
            mask_path = os.path.join(
                BASE_DIR,
                f"{material}_tracked_masks",
                os.path.splitext(frame_name)[0] + "_mask.png",
            )

            if not os.path.exists(mask_path):
                continue

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if mask is None:
                continue

            mask_binary = mask > 127

            union_mask[mask_binary] = 255

            combined_mask[mask_binary] = COLORS[material]

        # ----------------------------------------------------
        # RGB + mask overlay
        # ----------------------------------------------------

        overlay = rgb.copy()

        foreground = union_mask > 127

        overlay[foreground] = (
            0.55 * rgb[foreground] + 0.45 * combined_mask[foreground]
        ).astype(np.uint8)

        # ----------------------------------------------------
        # RGB × mask
        # ----------------------------------------------------

        masked_rgb = cv2.bitwise_and(rgb, rgb, mask=union_mask)

        # ----------------------------------------------------
        # Add labels
        # ----------------------------------------------------

        def label(image, text):

            image = image.copy()

            cv2.rectangle(image, (0, 0), (350, 50), (0, 0, 0), -1)

            cv2.putText(
                image,
                text,
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            return image

        rgb_panel = label(rgb, f"RGB | {frame_name}")

        mask_panel = label(combined_mask, "GOLD / SILVER / MATTE")

        overlay_panel = label(overlay, "RGB + TRACKING")

        masked_panel = label(masked_rgb, "RGB x UNION MASK")

        # ----------------------------------------------------
        # Combine
        # ----------------------------------------------------

        inspection = np.hstack(
            [
                rgb_panel,
                mask_panel,
                overlay_panel,
                masked_panel,
            ]
        )

        writer.write(inspection)

    writer.release()

    print(f"Inspection video saved:\n{output_path}")


def roi(mask_dir, npy_dir, output_dir):

    mask_path = Path(mask_dir)
    npy_path = Path(npy_dir)

    train_frames = [f.stem for f in (npy_path / "train").glob("*.npy")]
    val_frames = [f.stem for f in (npy_path / "val").glob("*.npy")]

    print(f"train frames {train_frames}")
    for frame in train_frames:
        spectral_cube = np.load(str(npy_path / (frame + ".npy")))
        kettles_processed = []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="ajar_rgb")
    parser.add_argument("--output-dir", type=str, default="ajar_rgb")
    parser.add_argument("--mask-t", action="store_true")
    parser.add_argument("--inspec", action="store_true")
    parser.add_argument("--segmentate", action="store_true")
    parser.add_argument("--roi", action="store_true")

    args = parser.parse_args()

    if args.mask_t:
        splits = ["gold", "silver", "matte"]
        input_path = Path(args.input_dir)

        for s in splits:
            img_frame = input_path / s / "r_0_mask.png"
            img = cv2.imread(img_frame)

            non_white_pixels = ~np.all(img == 255, axis=-1)
            img[non_white_pixels] = 0
            cv2.imwrite(img_frame, img)

    MODEL = "sam3.pt"
    BASE_DIR = args.input_dir

    FPS = 30

    IMG_SIZE = 640

    CONF = 0.7

    KETTLES = [
        "gold",
        "silver",
        "matte",
    ]

    # ============================================================
    # MATERIAL DESCRIPTIONS
    # ============================================================
    #
    # NOTE:
    # The current tracking method is initialized primarily from
    # the MANUAL MASK / BOUNDING BOX.
    #
    # These descriptions are useful metadata and can be used if
    # the installed SAM3 API supports text prompts, but the code
    # below does NOT pretend that a string description is being
    # passed to SAM3 when the API call is using only bboxes.
    # ============================================================

    MATERIAL_DESCRIPTIONS = {
        "gold": "gold reflective kettle",
        "silver": "silver reflective kettle",
        "matte": "white matte kettle",
    }

    # ============================================================
    # COLORS FOR VISUALIZATION
    # ============================================================

    COLORS = {
        "gold": (0, 215, 255),  # BGR yellow/gold
        "silver": (192, 192, 192),  # BGR gray
        "matte": (255, 255, 255),  # BGR white
    }

    # ============================================================
    # GET ORDERED FRAMES
    # ============================================================
    # ========================================================
    # CUDA CHECK
    # ========================================================

    if args.segmentate:
        # 0. Verify and Enforce CUDA
        if not torch.cuda.is_available():
            raise RuntimeError("❌ CUDA is not available in this environment!")

        DEVICE = "cuda:0"
        print(f"🖥️ Using Device: {torch.cuda.get_device_name(0)}")
        # ========================================================
        # GET COMPLETE SEQUENCE
        # ========================================================

        ordered_frames = get_ordered_frames(BASE_DIR)

        validate_frames(ordered_frames)

        # ========================================================
        # CREATE TEMP VIDEO
        # ========================================================

        temp_video_path = os.path.join(BASE_DIR, "temp_sequence.mp4")

        print()
        print("Creating complete temporal sequence...")

        create_temp_video(ordered_frames, temp_video_path, FPS)

        # ========================================================
        # TRACK EACH MATERIAL
        # ========================================================

        for material in KETTLES:
            track_material(material, ordered_frames, temp_video_path)

        # ========================================================
        # CREATE INSPECTION VIDEO
        # ========================================================

        inspection_video_path = os.path.join(BASE_DIR, "tracking_inspection.mp4")

        create_inspection_video(ordered_frames, inspection_video_path)

        # ========================================================
        # CLEAN TEMP VIDEO
        # ========================================================

        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

            print("Temporary video removed.")

        # ========================================================
        # DONE
        # ========================================================

        print()
        print("=" * 70)
        print("TRACKING COMPLETE")
        print("=" * 70)

        print(f"Gold masks:   {BASE_DIR}/gold_tracked_masks")

        print(f"Silver masks: {BASE_DIR}/silver_tracked_masks")

        print(f"Matte masks:  {BASE_DIR}/matte_tracked_masks")

        print(f"Inspection:   {inspection_video_path}")

    if args.roi:
        pass


if __name__ == "__main__":
    main()
