import glob
import os

import cv2
import numpy as np
import torch
from scipy import ndimage
from ultralytics.models.sam import SAM3SemanticPredictor

# 1. Hardware Initialization
if not torch.cuda.is_available():
    raise RuntimeError("❌ CUDA is not available in this environment!")

device_target = "cuda:0"
print(f"🖥️ Using Device: {torch.cuda.get_device_name(0)}")


def generate_statistical_mask(
    img: np.ndarray, percentile: int = 40, min_pixels: int = 500
) -> np.ndarray:
    """
    User's standard deviation method, upgraded to keep multiple detached
    objects (like calibration cubes in top-down views).
    """
    # Calculate std across the color channels (axis=-1)
    pixel_std = np.std(img, axis=-1)
    threshold = np.percentile(pixel_std, percentile)

    # 1. Raw boolean mask
    raw_mask = pixel_std > threshold

    # 2. OPEN FIRST: Remove isolated noise
    opened_mask = ndimage.binary_opening(raw_mask, structure=np.ones((3, 3)))

    # 3. CLOSE SECOND: Smooth object and fill small gaps
    smoothed_mask = ndimage.binary_closing(opened_mask, structure=np.ones((5, 5)))

    # 4. FILL HOLES
    filled_mask = ndimage.binary_fill_holes(smoothed_mask)

    # 5. CONNECTED COMPONENTS: Keep all large clusters (not just the single largest)
    labeled_mask, num_features = ndimage.label(filled_mask)
    final_mask = np.zeros_like(filled_mask, dtype=bool)

    if num_features > 0:
        component_sizes = np.bincount(labeled_mask.ravel())
        component_sizes[0] = 0  # Ignore background (label 0)

        # Find all labels that have more pixels than our minimum threshold
        valid_labels = np.where(component_sizes > min_pixels)[0]

        # Keep pixels matching any of the valid labels
        final_mask = np.isin(labeled_mask, valid_labels)
    else:
        final_mask = filled_mask

    # Convert boolean mask back to uint8 (0 and 255) for OpenCV compatibility
    return (final_mask * 255).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fills internal holes using OpenCV contour extraction."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(mask)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=-1)
    return filled_mask


def process_hybrid_segmentation(
    input_dir: str,
    output_dir: str,
    target_concepts: list[str],
    percentile: int = 50,
    confidence: float = 0.25,
):
    os.makedirs(output_dir, exist_ok=True)

    overrides = {
        "task": "segment",
        "mode": "predict",
        "model": "sam3.pt",
        "conf": confidence,
        "save": False,
        "device": device_target,
    }
    predictor = SAM3SemanticPredictor(overrides=overrides)

    image_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")))
    print(f"🚀 Processing {len(image_paths)} images using Hybrid Pipeline...")

    for img_path in image_paths:
        file_name = os.path.basename(img_path)
        img = cv2.imread(img_path)

        if img is None:
            continue

        h_rows, w_cols = img.shape[:2]

        # --- STEP A: Statistical Threshold Mask ---
        stat_mask = generate_statistical_mask(img, percentile=percentile)

        # --- STEP B: SAM Semantic Mask ---
        sam_mask = np.zeros((h_rows, w_cols), dtype=np.uint8)
        predictor.set_image(img_path)
        results = predictor(text=target_concepts)

        if results and len(results) > 0 and results[0].masks is not None:
            masks_tensor = results[0].masks.data
            for i in range(masks_tensor.shape[0]):
                single_mask = (masks_tensor[i].cpu().numpy() * 255).astype(np.uint8)
                sam_mask = cv2.bitwise_or(sam_mask, single_mask)

        # --- STEP C: Combine and Clean ---
        # Take the best of both worlds: OR them together
        combined_mask = cv2.bitwise_or(stat_mask, sam_mask)

        # Ensure no internal holes remain in the final merged mask
        final_solid_mask = fill_holes(combined_mask)

        # Apply to original image
        final_output = cv2.bitwise_and(img, img, mask=final_solid_mask)

        save_path = os.path.join(output_dir, file_name)
        cv2.imwrite(save_path, final_output)
        print(f"  └─ Saved: {file_name}")

    print("\n✅ Hybrid Processing complete!")


if __name__ == "__main__":
    INPUT_FOLDER = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_rgb"
    OUTPUT_FOLDER = (
        "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_mask_2"
    )
    CONCEPTS = ["pinecone", "turntable", "calibration cube", "object"]

    process_hybrid_segmentation(
        input_dir=INPUT_FOLDER,
        output_dir=OUTPUT_FOLDER,
        target_concepts=CONCEPTS,
        percentile=50,  # Your chosen threshold
        confidence=0.20,
    )
