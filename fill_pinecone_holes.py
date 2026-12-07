from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes


SOURCE = Path(
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_mask_3"
)
OUTPUT = SOURCE.with_name("pinecone_mask_3_hole_filled")

OUTPUT.mkdir(parents=True, exist_ok=True)

for frame_number in range(287, 360):  # 287 through 359, inclusive
    filename = f"frame_{frame_number:05d}.png.png"
    source_file = SOURCE / filename

    if not source_file.exists():
        print(f"Missing, skipped: {source_file}")
        continue

    with Image.open(source_file) as image:
        pixels = np.array(image.convert("L"))

    white_zone = pixels >= 128
    filled_zone = binary_fill_holes(white_zone)

    # Only turn enclosed holes white; keep every other pixel as it was.
    pixels[filled_zone & ~white_zone] = 255
    Image.fromarray(pixels).save(OUTPUT / filename)

    print(f"Saved: {OUTPUT / filename}")

print(f"Done. Filled masks are in: {OUTPUT}")
