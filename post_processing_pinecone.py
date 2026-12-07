import argparse
import glob
import os

import cv2
import numpy as np


def create_grabcut_mask(image_path, margin=10):
    """
    Uses Graph Cuts and Gaussian Mixture Models to mathematically
    segment the foreground from the background in an RGB image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # NumPy arrays define spatial geometry as [row, column].
    # img.shape[0] gives the number of rows (height).
    # img.shape[1] gives the number of columns (width).
    rows, cols = img.shape[:2]

    # 1. Initialize the mask and GMM arrays
    # GrabCut requires a blank mask matching the exact [row, column] dimensions.
    mask = np.zeros((rows, cols), np.uint8)

    # These arrays allocate memory for the internal Gaussian Mixture Models
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # 2. Define the starting bounding box (x, y, width, height)
    # We assume the outer 'margin' of pixels is definitively background.
    # Note: OpenCV rects use (x, y) which translates to (column, row) in NumPy.
    rect = (margin, margin, cols - 2 * margin, rows - 2 * margin)

    # 3. Execute GrabCut
    # cv2.GC_INIT_WITH_RECT tells the math model that everything outside the
    # rectangle is background. It then iteratively clusters the colors inside
    # to find the true object boundaries.
    iterations = 5
    cv2.grabCut(
        img, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT
    )

    # 4. Interpret the algorithmic output
    # GrabCut modifies the mask in-place with four possible pixel values:
    # 0 = Definite Background, 1 = Definite Foreground
    # 2 = Probable Background, 3 = Probable Foreground
    # We combine 1 and 3 to isolate the object.
    binary_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype("uint8")

    # 5. Mathematical smoothing
    # Apply a morphological Opening to destroy tiny isolated speckles of noise,
    # followed by a Closing to ensure the outer boundary is mathematically solid.
    kernel = np.ones((5, 5), np.uint8)
    clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

    return clean_mask


def main():
    parser = argparse.ArgumentParser(
        description="Generate robust segmentation masks using Graph Cuts (GrabCut)."
    )
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--margin",
        type=int,
        default=10,
        help="Pixels from the edge assumed to be background. Increase if the object is smaller.",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    image_files = sorted(glob.glob(os.path.join(args.input_dir, "*.png")))

    if not image_files:
        print(f"❌ No .png files found in: {args.input_dir}")
        return

    print(f"\n🚀 Found {len(image_files)} images. Executing GrabCut segmentation...")

    for file_path in image_files:
        base_name = os.path.basename(file_path)
        stem = os.path.splitext(base_name)[0]
        # Remove any _mask suffix if processing over previously failed masks
        stem = stem.replace("_mask", "")
        output_path = os.path.join(args.output_dir, f"{stem}_mask.png")

        try:
            mask = create_grabcut_mask(file_path, margin=args.margin)
            cv2.imwrite(output_path, mask)
            print(f"  └─ Saved: {stem}_mask.png")

        except Exception as e:
            print(f"  [ERROR] Failed to process {base_name}: {e}")

    print("\n✅ All robust masks generated!")


if __name__ == "__main__":
    main()
