import os
from pathlib import Path
import cv2
import numpy as np

# Define input and output base directories
INPUT_BASE = Path("/disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_rgb")
OUTPUT_BASE = Path("/disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_mask")

# Subfolders to process
SUBFOLDERS = ["train", "test", "val"]


def generate_colmap_masks():
    print("Starting mask extraction with binary hole filling...")

    for subfolder in SUBFOLDERS:
        input_dir = INPUT_BASE / subfolder
        output_dir = OUTPUT_BASE / subfolder

        # Ensure the specific output subfolder structure exists
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find all .png images in the input subfolder
        image_paths = list(input_dir.glob("*.png"))
        print(f"Processing '{subfolder}': Found {len(image_paths)} images.")

        for img_path in image_paths:
            # Read image in color (BGR)
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: Could not read {img_path.name}")
                continue

            # Create an initial mask where pixels are NOT completely black (0, 0, 0)
            is_black = (img[:, :, 0] == 0) & (img[:, :, 1] == 0) & (img[:, :, 2] == 0)
            raw_mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
            raw_mask[is_black] = 0  # Set black background regions to 0

            # --- HOLE FILLING BLOCK ---
            # Find external contours of the mask to ignore internal gaps/streaks
            contours, _ = cv2.findContours(
                raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # Create a clean canvas and draw the completely filled-in shapes
            final_mask = np.zeros_like(raw_mask)
            cv2.drawContours(final_mask, contours, -1, 255, thickness=cv2.FILLED)
            # ---------------------------

            # COLMAP multi-image mask naming rule: append .png to the full original filename
            output_filename = f"{img_path.name}.png"
            output_path = output_dir / output_filename

            # Save the clean 8-bit single-channel grayscale mask
            cv2.imwrite(str(output_path), final_mask)

    print(f"\nMask extraction complete! Outputs saved to: {OUTPUT_BASE}")


# if __name__ == "__main__":
#     generate_colmap_masks()
import os
import cv2
import numpy as np

RGB_ROOT = "/disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_rgb"
MASK_ROOT = "/disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_mask"
SPLITS = ["train", "val", "test"]

total_errors = 0
total_checked = 0

print("🔍 Starting structural dataset validation...")
print("==================================================")

for split in SPLITS:
    rgb_split_dir = os.path.join(RGB_ROOT, split)
    mask_split_dir = os.path.join(MASK_ROOT, split)

    # Check if subfolders exist
    if not os.path.exists(rgb_split_dir) or not os.path.exists(mask_split_dir):
        print(f"❌ Missing split folder directory for target: {split}")
        total_errors += 1
        continue

    rgb_files = sorted([f for f in os.listdir(rgb_split_dir) if f.endswith(".png")])
    mask_files = set(os.listdir(mask_split_dir))

    print(f"📁 Processing split [{split.upper()}]: Found {len(rgb_files)} RGBs")

    for rgb_name in rgb_files:
        total_checked += 1

        # COLMAP mapping rule for your setup: image.png -> image.png.png
        expected_mask_name = f"{rgb_name}.png"

        if expected_mask_name not in mask_files:
            print(
                f"  ❌ MISMATCH in [{split}]: No mask found matching RGB '{rgb_name}'"
            )
            print(f"     Expected mask filename: '{expected_mask_name}'")
            total_errors += 1
            continue

        # Paths to assets
        rgb_path = os.path.join(rgb_split_dir, rgb_name)
        mask_path = os.path.join(mask_split_dir, expected_mask_name)

        # Load images to check dimensions and color values
        rgb_img = cv2.imread(rgb_path)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if rgb_img is None or mask_img is None:
            print(f"  ❌ READ ERROR: Failed to load text files for {rgb_name}")
            total_errors += 1
            continue

        # Check dimensional alignment
        if rgb_img.shape[:2] != mask_img.shape[:2]:
            print(
                f"  ❌ SIZE MISMATCH in [{split}]: {rgb_name} {rgb_img.shape[:2]} vs Mask {mask_img.shape[:2]}"
            )
            total_errors += 1

        # Verify mask contains absolute background black pixels (0)
        if not np.any(mask_img == 0):
            print(
                f"  ⚠️ WARNING in [{split}]: Mask for {rgb_name} lacks absolute black (0) background pixels."
            )
            total_errors += 1

print("==================================================")
if total_errors == 0:
    print(
        f"✅ SUCCESS: Verified {total_checked} images! Every split is clean and ready for COLMAP processing."
    )
else:
    print(f"❌ Completed with {total_errors} critical data alignment issues found.")
