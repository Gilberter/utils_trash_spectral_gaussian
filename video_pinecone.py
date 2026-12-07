import os
import cv2
import argparse
import numpy as np
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Create a Silhouette IoU comparison video.")
    parser.add_argument("--dir1", type=str, default="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_rgb")
    parser.add_argument("--dir2", type=str, default="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_colmap/images")
    parser.add_argument("--output", type=str, default="silhouette_iou_comparison.mp4")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    images1 = sorted([f for f in os.listdir(args.dir1) if f.lower().endswith('.png')])
    video_writer = None

    for img_name in tqdm(images1, desc="Processing frames"):
        path1 = os.path.join(args.dir1, img_name)
        path2 = os.path.join(args.dir2, f"{os.path.splitext(img_name)[0]}.jpg")

        if not os.path.exists(path2):
            continue

        img1 = cv2.imread(path1)
        img2 = cv2.imread(path2)

        if img1 is None or img2 is None:
            continue

        h1, w1, _ = img1.shape
        h2, w2, _ = img2.shape
        if (h1, w1) != (h2, w2):
            img2 = cv2.resize(img2, (w1, h1)) # Match img1 dimensions perfectly


        b, g, r = cv2.split(img1)
        
        # print(f"\n[DEBUG] Stats for {img_name}:")
        # print(f"  Red   -> Min: {r.min():3}, Max: {r.max():3}, Mean: {r.mean():7.2f}, Std: {r.std():7.2f}")
        # print(f"  Green -> Min: {g.min():3}, Max: {g.max():3}, Mean: {g.mean():7.2f}, Std: {g.std():7.2f}")
        # print(f"  Blue  -> Min: {b.min():3}, Max: {b.max():3}, Mean: {b.mean():7.2f}, Std: {b.std():7.2f}")
        # --------------------

# 1. Mask Extraction (RGB side - Dark Background)
        bg_lower = np.array([0, 0, 0])
        
        # Increased to 40 to account for Blue mins around 22 and Green mins around 17
        bg_upper = np.array([40, 40, 40]) 
        
        # This creates a mask of the background (white where background is)
        bg_mask = cv2.inRange(img1, bg_lower, bg_upper)
        
        # Invert it so the foreground object becomes white (255) and background becomes black (0)
        mask1 = cv2.bitwise_not(bg_mask)

        # 2. Mask Extraction (COLMAP side - White Background)
        # Create a mask where the white background is 0, and everything else is 255
        # We look for pixels that are NOT completely white (255, 255, 255)
        lower_bound = np.array([0, 0, 0])
        upper_bound = np.array([245, 245, 245]) 
        mask2 = cv2.inRange(img2, lower_bound, upper_bound)

        # 3. Calculate Intersection over Union (IoU)
        # NumPy matrices: rows (height) and columns (width) match perfectly
        intersection = np.logical_and(mask1, mask2)
        union = np.logical_or(mask1, mask2)
        
        iou_score = 0.0
        if np.sum(union) > 0:
            iou_score = np.sum(intersection) / np.sum(union)

        # 4. Visualization Preparation
        # Convert single-channel masks back to 3-channel for stacking with original images
        mask1_vis = cv2.cvtColor(mask1, cv2.COLOR_GRAY2BGR)
        mask2_vis = cv2.cvtColor(mask2, cv2.COLOR_GRAY2BGR)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img1, "RGB Folder (Original)", (20, 50), font, 1.2, (0, 255, 0), 3)
        cv2.putText(img2, "COLMAP Folder (Original)", (20, 50), font, 1.2, (0, 255, 0), 3)
        cv2.putText(mask1_vis, "Foreground Mask (RGB)", (20, 50), font, 1.2, (0, 0, 255), 3)
        cv2.putText(mask2_vis, "Foreground Mask (COLMAP)", (20, 50), font, 1.2, (0, 0, 255), 3)

        top_row = cv2.hconcat([img1, img2])
        bottom_row = cv2.hconcat([mask1_vis, mask2_vis])
        combined_img = cv2.vconcat([top_row, bottom_row])
        height, width, _ = combined_img.shape

        # 5. Overlays
        texts_to_draw = [
            f"File: {img_name}",
            f"Silhouette IoU: {iou_score:.4f}"
        ]

        y_offset = height - 30
        for text in reversed(texts_to_draw):
            org = (30, y_offset)
            cv2.putText(combined_img, text, org, font, 1.2, (0, 0, 0), 6)
            cv2.putText(combined_img, text, org, font, 1.2, (0, 255, 255), 3)
            y_offset -= 45 

        if video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(args.output, fourcc, args.fps, (width, height))

        video_writer.write(combined_img)

    if video_writer is not None:
        video_writer.release()
        print(f"\n✅ Video saved successfully to {args.output}")

if __name__ == "__main__":
    main()