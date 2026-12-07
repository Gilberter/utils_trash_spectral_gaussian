# load_synthetic_cache.py

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from utils import (
    compute_global_stats,
    diagnostic_compare_normalizations,
    exr_sample_to_cube_synthetic,
    get_next_npy_dir,
    histogram_intensity,
    load_global_stats,
    load_mask,
    log_normalization,
    normalize_min_max_global,
    normalize_per_band,
    normalize_per_image,
    save_cube_npy,
    save_global_stats,
    save_rgb,
    snv_transformation,
)
from utils_color import spectrum_to_rgb

# ============================================================================
# CONSTANTS
# ============================================================================

SPLITS = ["train", "val", "test"]

DEFAULT_ROOT_DIR = "/disk/SYNTHETIC_NESPOF_DATA"

DEFAULT_OUTPUT_DIR = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/test"


# ============================================================================
# UTILITIES
# ============================================================================


def get_scene_root(root_dir, scene):
    """
    Return:

        /disk/SYNTHETIC_NESPOF_DATA/hotdog
    """

    return Path(root_dir) / scene


def get_extracted_path(root_dir, scene):
    """
    Return:

        /disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_extracted
    """

    return get_scene_root(root_dir, scene) / f"{scene}_extracted"


def get_mask_path(root_dir, scene):
    """
    Return:

        /disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_mask
    """

    return get_scene_root(root_dir, scene) / f"{scene}_mask"


def get_default_cache_path(root_dir, scene):
    """
    Persistent cache.

    Example:

        /disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_cache
    """

    return get_scene_root(root_dir, scene) / f"{scene}_cache"


def get_view_names(folder_path):
    """
    Get EXR view names from a wavelength directory.

    Example:

        view_0
        view_1
        view_2
        ...

    Assumes the last '_' separated component is the view index.
    """

    files = list(folder_path.glob("*.exr"))

    return sorted(
        [f.stem for f in files],
        key=lambda x: int(x.split("_")[-1]),
    )


# ============================================================================
# CACHE BUILDING
# ============================================================================


def build_cache(
    root_dir,
    scene,
    cache_dir,
    overwrite=False,
):
    """
    Convert the original EXR hyperspectral dataset into memory-mapped
    NumPy .npy files.

    This is the expensive operation.

    It should normally be executed ONCE.

    Result:

        scene_cache/
            train.npy
            val.npy
            test.npy
            train_views.txt
            val_views.txt
            test_views.txt
            metadata.json
    """

    root_dir = Path(root_dir)
    cache_dir = Path(cache_dir)

    scene_root = get_scene_root(root_dir, scene)
    extracted_path = get_extracted_path(root_dir, scene)

    print()
    print("=" * 80)
    print("BUILDING DATASET CACHE")
    print("=" * 80)
    print(f"Scene       : {scene}")
    print(f"Root        : {root_dir}")
    print(f"Extracted   : {extracted_path}")
    print(f"Cache       : {cache_dir}")
    print("=" * 80)
    print()

    if not extracted_path.exists():
        raise FileNotFoundError(f"Extracted dataset does not exist:\n{extracted_path}")

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------------
    # Discover wavelengths
    # ------------------------------------------------------------------------

    wavelengths = sorted(
        [d.stem for d in extracted_path.iterdir() if d.is_dir()],
        key=int,
    )

    if not wavelengths:
        raise RuntimeError(f"No wavelength directories found in:\n{extracted_path}")

    print(f"Number of wavelengths: {len(wavelengths)}")
    print(f"First wavelength     : {wavelengths[0]}")
    print(f"Last wavelength      : {wavelengths[-1]}")
    print()

    metadata = {
        "scene": scene,
        "root_dir": str(root_dir),
        "extracted_path": str(extracted_path),
        "cache_dir": str(cache_dir),
        "wavelengths": wavelengths,
        "num_wavelengths": len(wavelengths),
        "splits": {},
    }

    # ------------------------------------------------------------------------
    # Process every split
    # ------------------------------------------------------------------------

    for split in SPLITS:
        print()
        print("#" * 80)
        print(f"# SPLIT: {split}")
        print("#" * 80)

        first_wavelength_dir = extracted_path / wavelengths[0] / split

        if not first_wavelength_dir.exists():
            print(f"[WARNING] Split does not exist: {first_wavelength_dir}")

            continue

        view_names = get_view_names(first_wavelength_dir)

        if not view_names:
            print(f"[WARNING] No EXR files found in:\n{first_wavelength_dir}")

            continue

        print(f"Number of views: {len(view_names)}")

        output_path = cache_dir / f"{split}.npy"

        views_path = cache_dir / f"{split}_views.txt"

        # --------------------------------------------------------------------
        # Existing cache
        # --------------------------------------------------------------------

        if output_path.exists() and not overwrite:
            print()
            print(f"[CACHE EXISTS] {output_path}")
            print("Skipping this split.")

            # Still make sure the views file exists.
            if not views_path.exists():
                with open(
                    views_path,
                    "w",
                ) as f:
                    f.writelines(f"{view_name}\n" for view_name in view_names)

            try:
                cached = np.load(
                    output_path,
                    mmap_mode="r",
                )

                metadata["splits"][split] = {
                    "num_views": len(view_names),
                    "shape": list(cached.shape),
                    "dtype": str(cached.dtype),
                    "cube_file": str(output_path),
                    "views_file": str(views_path),
                }

                del cached

            except Exception as e:
                print(f"[WARNING] Could not inspect existing cache: {e}")

            continue

        # --------------------------------------------------------------------
        # Remove old cache if overwrite=True
        # --------------------------------------------------------------------

        if output_path.exists() and overwrite:
            print(f"Removing existing cache: {output_path}")

            output_path.unlink()

        # --------------------------------------------------------------------
        # Read first cube
        # --------------------------------------------------------------------

        print()
        print("Reading first EXR to determine shape...")

        first_cube = exr_sample_to_cube_synthetic(
            extracted_path,
            split,
            f"{view_names[0]}.exr",
        )

        first_cube = np.asarray(
            first_cube,
            dtype=np.float32,
        )

        cube_shape = first_cube.shape

        full_shape = (
            len(view_names),
            *cube_shape,
        )

        print(f"Cube shape : {cube_shape}")
        print(f"Dataset    : {full_shape}")
        print(f"Dtype      : {first_cube.dtype}")

        total_bytes = np.prod(full_shape) * np.dtype(np.float32).itemsize

        total_gb = total_bytes / (1024**3)

        print(f"Estimated cache size: {total_gb:.2f} GB")

        # --------------------------------------------------------------------
        # Create memory-mapped .npy
        # --------------------------------------------------------------------

        print()
        print(f"Creating memory-mapped file:\n{output_path}")

        mmap = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.float32,
            shape=full_shape,
        )

        # --------------------------------------------------------------------
        # Store first cube
        # --------------------------------------------------------------------

        mmap[0] = first_cube

        start_time = time.time()

        # --------------------------------------------------------------------
        # Store remaining cubes
        # --------------------------------------------------------------------

        for i, view_name in enumerate(
            view_names[1:],
            start=1,
        ):
            cube = exr_sample_to_cube_synthetic(
                extracted_path,
                split,
                f"{view_name}.exr",
            )

            cube = np.asarray(
                cube,
                dtype=np.float32,
            )

            if cube.shape != cube_shape:
                raise RuntimeError(
                    f"Cube shape mismatch.\n"
                    f"Expected: {cube_shape}\n"
                    f"Got     : {cube.shape}\n"
                    f"View    : {view_name}"
                )

            mmap[i] = cube

            # ---------------------------------------------------------------
            # Progress
            # ---------------------------------------------------------------

            processed = i + 1

            if processed % 10 == 0 or processed == len(view_names):
                elapsed = time.time() - start_time

                rate = processed / elapsed if elapsed > 0 else 0

                remaining = len(view_names) - processed

                eta = remaining / rate if rate > 0 else 0

                print(
                    f"[{split}] "
                    f"{processed:5d}/"
                    f"{len(view_names):5d} "
                    f"("
                    f"{100.0 * processed / len(view_names):6.2f}%"
                    f") | "
                    f"{rate:.2f} views/s | "
                    f"ETA {eta / 60:.1f} min"
                )

        # --------------------------------------------------------------------
        # Flush to disk
        # --------------------------------------------------------------------

        mmap.flush()

        del mmap

        # --------------------------------------------------------------------
        # Save view names
        # --------------------------------------------------------------------

        with open(
            views_path,
            "w",
        ) as f:
            for view_name in view_names:
                f.write(f"{view_name}\n")

        metadata["splits"][split] = {
            "num_views": len(view_names),
            "shape": list(full_shape),
            "dtype": "float32",
            "cube_file": str(output_path),
            "views_file": str(views_path),
        }

        print()
        print(f"Finished {split}: {output_path}")

    # ------------------------------------------------------------------------
    # Save metadata
    # ------------------------------------------------------------------------

    metadata_path = cache_dir / "metadata.json"

    with open(
        metadata_path,
        "w",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=4,
        )

    print()
    print("=" * 80)
    print("CACHE BUILD FINISHED")
    print("=" * 80)
    print(f"Cache directory: {cache_dir}")
    print(f"Metadata       : {metadata_path}")
    print("=" * 80)
    print()


# ============================================================================
# CACHE LOADING
# ============================================================================


def load_cached_split(
    cache_dir,
    split,
    samples=None,
):
    """
    Load a cached split using NumPy memory mapping.

    IMPORTANT:

        mmap_mode='r'

    means the complete dataset is NOT loaded into RAM.

    Only requested pages are read.
    """

    cache_dir = Path(cache_dir)

    cube_path = cache_dir / f"{split}.npy"

    views_path = cache_dir / f"{split}_views.txt"

    if not cube_path.exists():
        raise FileNotFoundError(
            f"Cache not found:\n"
            f"{cube_path}\n\n"
            f"Run:\n"
            f"python load_synthetic.py "
            f"--scene <scene> --build-cache"
        )

    if not views_path.exists():
        raise FileNotFoundError(f"View list not found:\n{views_path}")

    # ------------------------------------------------------------------------
    # MEMORY MAP
    # ------------------------------------------------------------------------

    cubes = np.load(
        cube_path,
        mmap_mode="r",
    )

    with open(
        views_path,
        "r",
    ) as f:
        view_names = [line.strip() for line in f if line.strip()]

    if len(view_names) != cubes.shape[0]:
        raise RuntimeError(
            f"Cache/view mismatch for {split}.\n"
            f"Cache contains {cubes.shape[0]} views.\n"
            f"View file contains {len(view_names)} names."
        )

    # ------------------------------------------------------------------------
    # Optional sampling
    # ------------------------------------------------------------------------

    if samples is not None:
        samples = min(
            samples,
            len(view_names),
        )

        cubes = cubes[:samples]

        view_names = view_names[:samples]

    print(
        f"[CACHE] {split}: "
        f"shape={cubes.shape}, "
        f"dtype={cubes.dtype}, "
        f"views={len(view_names)}"
    )

    return cubes, view_names


# ============================================================================
# LOAD COMPLETE DATASET
# ============================================================================


def load_cached_dataset(
    cache_dir,
    samples=None,
):
    """
    Load train/val/test from cache.

    Returns memory-mapped arrays.
    """

    dataset = {}

    for split in SPLITS:
        try:
            cubes, view_names = load_cached_split(
                cache_dir,
                split,
                samples,
            )

            dataset[split] = {
                "cubes": cubes,
                "view_names": view_names,
            }

        except FileNotFoundError:
            print(f"[WARNING] No cache for {split}")

            dataset[split] = {
                "cubes": None,
                "view_names": [],
            }

    return dataset


# ============================================================================
# OPTIONAL NODE-LOCAL CACHE
# ============================================================================


def prepare_local_cache(
    persistent_cache,
    local_cache,
):
    """
    Copy the persistent cache to node-local storage.

    This is useful for Slurm jobs.

    Example:

        persistent:
            /disk/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_cache

        local:
            /scratch/$USER/hotdog_cache

    If local cache already exists, no copy is performed.
    """

    persistent_cache = Path(persistent_cache)

    local_cache = Path(local_cache)

    metadata_file = persistent_cache / "metadata.json"

    if not metadata_file.exists():
        raise FileNotFoundError(f"Persistent cache does not exist:\n{persistent_cache}")

    local_metadata = local_cache / "metadata.json"

    # ------------------------------------------------------------------------
    # Already copied
    # ------------------------------------------------------------------------

    if local_metadata.exists():
        print()
        print("[LOCAL CACHE] Already exists:")
        print(local_cache)
        print()

        return local_cache

    # ------------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("COPYING CACHE TO NODE-LOCAL STORAGE")
    print("=" * 80)
    print(f"Source : {persistent_cache}")
    print(f"Target : {local_cache}")
    print("=" * 80)

    local_cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copytree(
        persistent_cache,
        local_cache,
        dirs_exist_ok=True,
    )

    print()
    print("[LOCAL CACHE] Copy finished.")
    print()

    return local_cache


# ============================================================================
# NORMALIZATION
# ============================================================================
def normalize_cube(cube, norm, percentile, global_stats=None):
    """
    percentile == 0.0 is treated as "no clipping" (backward compatible
    with the old CLI default) and is converted to None internally.
    """
    p = None if percentile == 0.0 else percentile

    if norm == "log":
        return log_normalization(cube)

    elif norm == "min-max":
        return normalize_per_image(cube, percentile=p)

    elif norm == "per-band":
        return normalize_per_band(cube, percentile=p)

    elif norm == "global":
        if global_stats is None:
            raise ValueError("norm='global' requires precomputed global_stats.")
        return normalize_min_max_global(cube, global_stats)

    elif norm == "global-per-band":
        if global_stats is None or not global_stats.get("per_band", False):
            raise ValueError(
                "norm='global-per-band' requires per_band=True global_stats."
            )
        return normalize_min_max_global(cube, global_stats)

    elif norm == "clamp":
        return np.clip(cube, 0.0, 1.0)

    elif norm == "svn":
        return snv_transformation(cube)

    else:
        raise ValueError(f"Unknown normalization: {norm}")


# ============================================================================
# METADATA
# ============================================================================


def save_normalization_metadata(
    output_dir,
    view_name,
    scene,
    split,
    norm,
    percentile,
    source,
    global_stats=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / f"{view_name}_norm.txt"

    with open(metadata_path, "w") as f:
        f.write(f"Normalization method used: {norm}\n")
        f.write(f"Target scene: {scene}\n")
        f.write(f"Split: {split}\n")
        f.write(f"Percentile: {percentile}\n")
        f.write("If percentile is 0 or None, min-max uses raw min/max (no clipping).\n")
        f.write(f"Source: {source}\n")

        if global_stats is not None:
            f.write("\n--- Global dataset statistics used ---\n")
            f.write(f"Computed over splits: {global_stats.get('splits_used')}\n")
            f.write(f"Per-band: {global_stats.get('per_band')}\n")
            f.write(
                f"Percentile used for global stats: {global_stats.get('percentile')}\n"
            )
            f.write(f"Min: {global_stats.get('min')}\n")
            f.write(f"Max: {global_stats.get('max')}\n")


# ============================================================================
# PROCESS DATASET
# ============================================================================


def process_dataset(
    args,
    cache_dir,
):
    """
    Main normalization/output pipeline.

    The important optimization is:

        np.load(..., mmap_mode='r')

    No EXR files are read here.
    """

    scene = args.scene

    # ------------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------------

    scene_root = get_scene_root(
        args.root_dir,
        scene,
    )

    mask_path = get_mask_path(
        args.root_dir,
        scene,
    )

    # ------------------------------------------------------------------------
    # Output paths
    # ------------------------------------------------------------------------

    save_dir_output = Path(args.save_dir_output) / scene

    if args.save_dir_npy:
        save_npy_root = scene_root / args.save_dir_npy

    else:
        save_npy_root = get_next_npy_dir(scene_root, scene, "npy")

    if args.save_dir_rgb:
        save_rgb_root = scene_root / args.save_dir_rgb

    else:
        save_rgb_root = get_next_npy_dir(scene_root, scene, "rgb")

    # ------------------------------------------------------------------------
    # Print configuration
    # ------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("DATASET PROCESSING")
    print("=" * 80)
    print(f"Scene       : {scene}")
    print(f"Cache       : {cache_dir}")
    print(f"Normalization: {args.norm}")
    print(f"Percentile  : {args.use_percentile}")
    print(f"Samples     : {args.samples}")
    print(f"Save NPY    : {args.save_npy}")
    print(f"Save RGB    : {args.save_rgb}")
    print(f"Diagnostics : {args.run_diag}")
    print(f"Mask        : {args.mask}")
    print(f"Output NPY  : {save_npy_root}")
    print(f"Output RGB  : {save_rgb_root}")
    print("=" * 80)
    print()

    # ------------------------------------------------------------------------
    # Load cached dataset
    # ------------------------------------------------------------------------

    dataset = load_cached_dataset(
        cache_dir,
        args.samples,
    )

    global_stats = None
    diag_global = diag_global_pb = None

    if args.norm in ("global", "global-per-band"):
        tag = "global_pb" if args.norm == "global-per-band" else "global"
        global_stats = load_global_stats(cache_dir, tag=tag)
        if global_stats is None:
            print(
                f"[GLOBAL STATS] Not cached — computing (per_band={args.norm == 'global-per-band'})..."
            )
            global_stats = compute_global_stats(
                cache_dir,
                splits=tuple(args.global_splits),
                per_band=(args.norm == "global-per-band"),
                percentile=(
                    None if args.use_percentile == 0.0 else args.use_percentile
                ),
                sample_stride=args.global_stride,
            )
            save_global_stats(global_stats, cache_dir, tag=tag)

    if args.run_diag:
        diag_global = load_global_stats(cache_dir, tag="global")
        if diag_global is None:
            diag_global = compute_global_stats(
                cache_dir,
                splits=tuple(args.global_splits),
                per_band=False,
                percentile=None,
                sample_stride=args.global_stride,
            )
            save_global_stats(diag_global, cache_dir, tag="global")

        diag_global_pb = load_global_stats(cache_dir, tag="global_pb")
        if diag_global_pb is None:
            diag_global_pb = compute_global_stats(
                cache_dir,
                splits=tuple(args.global_splits),
                per_band=True,
                percentile=None,
                sample_stride=args.global_stride,
            )
            save_global_stats(diag_global_pb, cache_dir, tag="global_pb")

    # ------------------------------------------------------------------------
    # Process
    # ------------------------------------------------------------------------

    for split in SPLITS:
        cubes = dataset[split]["cubes"]
        view_names = dataset[split]["view_names"]

        if cubes is None:
            continue

        print()
        print("=" * 80)
        print(f"PROCESSING SPLIT: {split}")
        print("=" * 80)

        for idx, view_name in enumerate(view_names):
            start_time = time.time()

            # ---------------------------------------------------------------
            # IMPORTANT:
            #
            # This accesses only one cube from the mmap.
            #
            # The entire dataset is NOT loaded into RAM.
            # ---------------------------------------------------------------

            cube = cubes[idx]

            print()
            print(f"[{split}] {idx + 1}/{len(view_names)} {view_name}")

            print(f"Cube shape: {cube.shape}")

            # ---------------------------------------------------------------
            # Diagnostics
            # ---------------------------------------------------------------

            if args.run_diag:
                test_save_path_image = save_dir_output / f"{split}-{args.norm}"

                test_save_path_image.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if args.mask:
                    mask = load_mask(
                        str(mask_path),
                        split,
                        idx,
                    )

                else:
                    mask = np.ones(
                        (
                            cube.shape[0],
                            cube.shape[1],
                        ),
                        dtype=np.float32,
                    )

                print(f"Mask shape: {mask.shape}")

                histogram_intensity(
                    cube,
                    str(test_save_path_image),
                    view_name,
                    mask,
                )

                diagnostic_compare_normalizations(
                    cube,
                    str(test_save_path_image),
                    view_name,
                    percentile=args.use_percentile
                    if args.use_percentile != 0.0
                    else 99.9,
                    global_stats=diag_global,
                    global_stats_per_band=diag_global_pb,
                )

                continue

            # ---------------------------------------------------------------
            # Normalization
            # ---------------------------------------------------------------

            cube_norm = normalize_cube(
                cube,
                args.norm,
                args.use_percentile,
                global_stats=global_stats,
            )

            # ---------------------------------------------------------------
            # Save RGB
            # ---------------------------------------------------------------

            if args.save_rgb:
                rgb_start = time.time()

                cube_rgb = spectrum_to_rgb(cube_norm)

                rgb_output_dir = save_rgb_root / split

                save_rgb(
                    cube_rgb,
                    str(rgb_output_dir),
                    view_name,
                )

                print(f"RGB save: {time.time() - rgb_start:.3f}s")

                del cube_rgb

            # ---------------------------------------------------------------
            # Save NPY
            # ---------------------------------------------------------------

            if args.save_npy:
                npy_output_dir = save_npy_root / split

                save_cube_npy(
                    cube_norm,
                    str(npy_output_dir),
                    view_name,
                )

                save_normalization_metadata(
                    npy_output_dir,
                    view_name,
                    scene,
                    split,
                    args.norm,
                    args.use_percentile,
                    str(Path(cache_dir) / f"{split}.npy"),
                    global_stats=global_stats,
                )

            # ---------------------------------------------------------------
            # Release normalized cube
            # ---------------------------------------------------------------

            del cube_norm

            elapsed = time.time() - start_time

            print(f"Total view time: {elapsed:.3f}s")

        print()
        print(f"Finished split: {split}")


# ============================================================================
# ARGUMENT PARSER
# ============================================================================


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Fast hyperspectral synthetic dataset loader with persistent NumPy cache."
        )
    )

    # ------------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--root-dir",
        type=str,
        default=DEFAULT_ROOT_DIR,
    )

    parser.add_argument(
        "--scene",
        type=str,
        default="hotdog",
        choices=[
            "hotdog",
            "ajar",
            "cbox_sphere",
            "cbox_dragon",
        ],
    )

    # ------------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=("Persistent cache directory. Default: <scene>/<scene>_cache"),
    )

    parser.add_argument(
        "--build-cache",
        action="store_true",
        help=("Build EXR -> NumPy cache and exit."),
    )

    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help=("Overwrite existing cache."),
    )

    # ------------------------------------------------------------------------
    # Node-local cache
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--local-cache-dir",
        type=str,
        default=None,
        help=("Optional node-local cache. Example: /scratch/$USER/hotdog_cache"),
    )

    parser.add_argument(
        "--use-local-cache",
        action="store_true",
        help=("Copy persistent cache to local node storage and process from there."),
    )

    # ------------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--save-dir-output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--save-dir-npy",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--save-dir-rgb",
        type=str,
        default=None,
    )

    # ------------------------------------------------------------------------
    # Dataset sampling
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help=("Number of views per split. Default: all."),
    )

    # ------------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------------
    parser.add_argument(
        "--norm",
        type=str,
        default="min-max",
        choices=[
            "min-max",
            "per-band",
            "global",
            "global-per-band",
            "log",
            "clamp",
            "svn",
        ],
    )

    parser.add_argument(
        "--global-stride",
        type=int,
        default=1,
        help="Subsample every Nth view when scanning the whole dataset for global stats.",
    )

    parser.add_argument(
        "--global-splits",
        nargs="+",
        default=["train"],
        help="Which splits to include when computing global dataset statistics.",
    )

    parser.add_argument(
        "--use-percentile",
        type=float,
        default=0.0,
        help=("Percentile parameter for min-max normalization."),
    )

    # ------------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--run-diag",
        action="store_true",
    )

    parser.add_argument(
        "--save-npy",
        action="store_true",
    )

    parser.add_argument(
        "--save-rgb",
        action="store_true",
    )

    parser.add_argument(
        "--mask",
        action="store_true",
    )

    # ------------------------------------------------------------------------
    # Backwards compatibility
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--use-scene-root",
        action="store_true",
    )

    parser.add_argument(
        "--optimize",
        action="store_true",
    )

    return parser.parse_args()


# ============================================================================
# MAIN
# ============================================================================


def main():

    args = parse_args()

    # ------------------------------------------------------------------------
    # Determine persistent cache
    # ------------------------------------------------------------------------

    if args.cache_dir is None:
        cache_dir = get_default_cache_path(
            args.root_dir,
            args.scene,
        )

    else:
        cache_dir = Path(args.cache_dir)

    cache_dir = Path(cache_dir)

    # ------------------------------------------------------------------------
    # BUILD CACHE MODE
    # ------------------------------------------------------------------------

    if args.build_cache:
        build_cache(
            root_dir=args.root_dir,
            scene=args.scene,
            cache_dir=cache_dir,
            overwrite=args.overwrite_cache,
        )

        return

    # ------------------------------------------------------------------------
    # OPTIONAL LOCAL CACHE
    # ------------------------------------------------------------------------

    processing_cache = cache_dir

    if args.use_local_cache:
        if args.local_cache_dir is None:
            raise ValueError("--use-local-cache requires --local-cache-dir")

        processing_cache = prepare_local_cache(
            persistent_cache=cache_dir,
            local_cache=args.local_cache_dir,
        )

    # ------------------------------------------------------------------------
    # PROCESS DATA
    # ------------------------------------------------------------------------

    process_dataset(
        args=args,
        cache_dir=processing_cache,
    )


# ============================================================================
# ENTRY POINT
# ============================================================================


if __name__ == "__main__":
    main()
