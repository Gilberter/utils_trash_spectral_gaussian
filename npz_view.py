from pathlib import Path

import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_PATH = Path(
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first/cube.npy"
)  # Works with .npz or .npy
OUT_DIR = Path(
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/mine_first_npy"
)  # Output folder for view_000.npy ...
ARRAY_KEY = None  # Set to e.g. "cube" or "arr_0", or leave None to auto-detect 4D array
SAVE_SEG_IF_PRESENT = (
    True  # Also splits 3D (V, H, W) seg array if found inside the .npz
)

# ============================================================
# LOAD & SPLIT INTO view_000.npy ... view_024.npy
# ============================================================
OUT_DIR.mkdir(parents=True, exist_ok=True)

if INPUT_PATH.suffix == ".npz":
    archive = np.load(INPUT_PATH)
    print("Keys found in .npz:", list(archive.keys()))

    # Pick specified key or automatically find the 4D hyperspectral cube (V, H, W, B)
    if ARRAY_KEY is not None:
        cube = archive[ARRAY_KEY]
    else:
        candidates = [k for k in archive.keys() if archive[k].ndim == 4]
        if not candidates:
            raise ValueError(
                f"No 4D (V, H, W, B) array found in {INPUT_PATH}. Keys: {list(archive.keys())}"
            )
        ARRAY_KEY = candidates[0]
        cube = archive[ARRAY_KEY]

    print(f"Extracting '{ARRAY_KEY}' with shape {cube.shape} and dtype {cube.dtype}...")
    V = cube.shape[0]
    for v in range(V):
        out_file = OUT_DIR / f"view_{v:03d}.npy"
        np.save(out_file, np.ascontiguousarray(cube[v]))

    # Optional: extract segmentation masks and wavelengths if bundled in the same .npz
    if SAVE_SEG_IF_PRESENT:
        seg_candidates = [
            k
            for k in archive.keys()
            if archive[k].ndim == 3 and archive[k].shape[0] == V
        ]
        if seg_candidates:
            seg_key = seg_candidates[0]
            seg = archive[seg_key]
            for v in range(V):
                np.save(OUT_DIR / f"seg_{v:03d}.npy", np.ascontiguousarray(seg[v]))
            print(f"Also split '{seg_key}' into seg_000.npy ... seg_{V - 1:03d}.npy")

    if "wavelengths" in archive:
        np.save(OUT_DIR / "wavelengths.npy", archive["wavelengths"])

elif INPUT_PATH.suffix == ".npy":
    # Memory-mapped read: streams one view at a time with minimal RAM usage
    cube = np.load(INPUT_PATH, mmap_mode="r")
    assert cube.ndim == 4, f"Expected 4D array (V, H, W, B), got {cube.shape}"
    V = cube.shape[0]
    for v in range(V):
        out_file = OUT_DIR / f"view_{v:03d}.npy"
        np.save(out_file, np.asarray(cube[v]))

else:
    raise ValueError(f"Unsupported file extension: {INPUT_PATH.suffix}")

# ============================================================
# VERIFY OUTPUT
# ============================================================
sample = np.load(OUT_DIR / "view_000.npy", mmap_mode="r")
print(f"Saved {V} views to {OUT_DIR.resolve()}")
print(f"Sample file view_000.npy -> shape: {sample.shape}, dtype: {sample.dtype}")


# # So i want from a .npy get all the views from that .npy

# INPUT_PATH  = Path(".npy")
# OUTPUT_PATH = Path("folder")

# OUTPUT_PATH.mkdir(exist_ok=True)

# CUBE = np.load(INPUT_PATH,mmap_mode="r") # (View,H,W,B)

# views = CUBE.shape[0]

# for v in views:
#     out_file = OUTPUT_PATH / "view_{v:03d}.npy"
#     np.save(out_file, np.asarray(cube[v]))
