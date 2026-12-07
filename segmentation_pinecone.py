import os
import glob
import cv2
import re
import torch
import numpy as np
from ultralytics.models.sam import SAM3VideoSemanticPredictor
from pathlib import Path

pinecone_folder = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_rgb"
mask_folder = (
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_manual_mask"
)
postprocess_mask_folder = (
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_mask_all"
)

CONF = 0.5
IMG_SIZE = 644
MODEL = "sam3.pt"


def fill_holes(mask, max_hole_area=500):
    """
    Fills internal holes in a binary mask that are smaller than max_hole_area.
    This prevents aggressive filling of large intentional gaps and preserves outer edges.
    """
    filled_mask = mask.copy()

    # RETR_CCOMP retrieves all contours and organizes them into a 2-level hierarchy.
    # Level 1: External boundaries. Level 2: Internal boundaries (holes).
    contours, hierarchy = cv2.findContours(
        filled_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is not None:
        for i, contour in enumerate(contours):
            # hierarchy[0][i][3] holds the index of the parent contour.
            # If it is NOT -1, it means this contour is inside another contour (a hole).
            parent_idx = hierarchy[0][i][3]
            if parent_idx != -1:
                area = cv2.contourArea(contour)
                # Only fill the hole if it is smaller than our aggressive threshold
                if area < max_hole_area:
                    cv2.drawContours(filled_mask, [contour], 0, 255, -1)

    return filled_mask


def extract_number(path):
    # Check if the path ends with the .png extension
    if path.lower().endswith(".png"):
        match = re.search(r"\d+", Path(path).name)
        return int(match.group())

    # Return 0 (or None) if it is not a PNG file
    raise ValueError(
        f"Invalid file type: The path '{path}' must have a .png extension."
    )


def read_manual_mask(masks_path):
    masks = []
    for path in masks_path:
        mask = cv2.imread(path)

        # Keep white pixels, set everything else to black
        non_white_pixels = ~np.all(mask == 255, axis=-1)
        mask[non_white_pixels] = 0

        # Convert to grayscale
        gray_mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # Create a boolean/uint8 binary mask
        binary_mask = (gray_mask > 127).astype(np.uint8) * 255
        masks.append(binary_mask)

    return np.stack(masks)


def get_bbox_from_mask(mask):
    """
    Converts binary mask to [x_min, y_min, x_max, y_max].
    NumPy where() returns (rows, columns) -> (y, x)
    """
    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) == 0 or len(x_indices) == 0:
        return None

    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)

    return [int(x_min), int(y_min), int(x_max), int(y_max)]


def save_img(img: np.ndarray, output_folder, filename):
    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, img)


def create_temp_video(frames, output_path, fps=30.0):
    """Compiles a list of frame paths into a temporary mp4 video."""
    if not frames:
        return

    sample = cv2.imread(frames[0])
    h, w = sample.shape[:2]  # rows, columns
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for f in frames:
        out.write(cv2.imread(f))
    out.release()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. SAM tracking requires a GPU.")

    DEVICE = "cuda:0"
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    frame_paths = glob.glob(f"{pinecone_folder}/*")
    mask_paths = glob.glob(f"{mask_folder}/*")
    frame_paths = sorted(frame_paths, key=extract_number)
    mask_paths = sorted(mask_paths, key=extract_number)

    masks = read_manual_mask(mask_paths)

    print(f"Total Frames {len(frame_paths)}")

    # Corrected slices based on your frame counts (0-indexed, end exclusive)
    angles_0_frames = frame_paths[0:72]  # Frames 1 to 72
    angle_20_frames = frame_paths[72:143]  # Frames 73 to 143
    angle_40_frames = frame_paths[143:215]  # Frames 144 to 215
    angle_60_frames = frame_paths[215:286]  # Frames 216 to 286
    angle_80_frames = frame_paths[286:358]  # Frames 287 to 358
    angles = [
        (angles_0_frames, masks[0], mask_paths[0], "angle_0"),
        (angle_20_frames, masks[1], mask_paths[1], "angle_20"),
        (angle_40_frames, masks[2], mask_paths[2], "angle_40"),
        (angle_60_frames, masks[3], mask_paths[3], "angle_60"),
        (angle_80_frames, masks[4], mask_paths[4], "angle_80"),
    ]

    for angle_frames, manual_mask, mask_path, angle_name in angles:
        print(f"--- Processing {angle_name} ({len(angle_frames)} frames) ---")

        # Initialize the SAM3VideoSemanticPredictor directly with overrides
        overrides = dict(
            model=MODEL, device=DEVICE, imgsz=IMG_SIZE, conf=CONF, quantize="fp32"
        )
        predictor = SAM3VideoSemanticPredictor(overrides=overrides)

        output_dir = f"test/pinecone/output_{angle_name}"  # Annotated visuals
        output_mask_dir = os.path.join(
            postprocess_mask_folder, angle_name
        )  # Pure binary masks
        temp_vid_path = f"test/pinecone/temp_{angle_name}.mp4"
        first_frame_name = os.path.basename(angle_frames[0])
        last_frame_name = os.path.basename(angle_frames[-1])
        mask_name = os.path.basename(mask_path)
        print(
            f"VERIFY -> First frame: {first_frame_name} | Last frame: {last_frame_name} | Mask: {mask_name}"
        )
        # 1. Get bbox prompt
        bbox_prompt = get_bbox_from_mask(manual_mask)
        if not bbox_prompt:
            print(f"Skipping {angle_name}: Manual mask is empty.")
            continue

        # 2. Compile video so Ultralytics handles it as a sequence
        create_temp_video(angle_frames, temp_vid_path)

        # 3. Predict on the video file with both bbox and text prompts using the predictor call
        results = predictor(
            source=temp_vid_path,
            bboxes=[bbox_prompt],
            text=["table foreground objects pinecone and little box"],
            stream=True,
        )

        # 4. Iterate through predictions and save
        for i, result in enumerate(results):
            filename = os.path.basename(angle_frames[i])

            # Save the annotated visual frame (image + mask overlay)
            annotated_frame = result.plot()
            save_img(annotated_frame, output_dir, filename)

            # Extract and save the pure black & white mask
            if result.masks is not None:
                # result.masks.data is shape (N, H, W). Combine all detected objects.
                mask_tensor = result.masks.data.cpu().numpy()
                combined_mask = np.any(mask_tensor, axis=0).astype(np.uint8) * 255

                # Resize the mask back to original image dimensions if Ultralytics scaled it
                orig_h, orig_w = result.orig_shape  # (rows, columns)
                if combined_mask.shape != (orig_h, orig_w):
                    combined_mask = cv2.resize(
                        combined_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                    )
                combined_mask = fill_holes(combined_mask, max_hole_area=1000)
            else:
                # If nothing was detected, output a black frame
                orig_h, orig_w = result.orig_shape
                combined_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

            # Save the pure binary mask
            save_img(combined_mask, output_mask_dir, filename)

        # Clean up the temporary video
        if os.path.exists(temp_vid_path):
            os.remove(temp_vid_path)

        print(f"Finished {angle_name}.")
        print(f"Annotated frames: {output_dir}")
        print(f"Binary masks: {output_mask_dir}")


if __name__ == "__main__":
    main()
