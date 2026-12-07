#!/usr/bin/env python3
"""Normalize a directory of NumPy arrays with shared dataset-wide min/max.

The input directory may contain a flat collection of .npy files or a nested
layout such as train/, val/, and test/. By default, statistics are fitted on
train/ when that split exists, otherwise on every discovered .npy file. All
selected files are normalized with those same statistics, and the relative
folder structure and filenames are preserved under the output directory.

Examples:
    python normalization_dataset.py \
        --input-dir /data/scene/scene_npy \
        --output-dir /data/scene/scene_npy_global

    python normalization_dataset.py \
        --input-dir /data/my_dataset \
        --output-dir /data/my_dataset_normalized \
        --fit-splits train --norm global --percentile 99.9

This script is standalone; it does not import the heavier EXR/RGB utilities
from load_synthetic_cache.py. Arrays are scanned and written in chunks so
large .npy files do not need to fit in RAM.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_CHUNK_MIB = 64
DEFAULT_PERCENTILE_SAMPLES = 2_000_000
DEFAULT_EXCLUDED_DIRS = (".git", "__pycache__", ".ipynb_checkpoints")


def path_is_within(path: Path, parent: Path) -> bool:
    """Return whether path is parent or one of its descendants."""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def discover_npy_files(
    input_dir: Path,
    recursive: bool,
    output_dir: Path,
    exclude_dirs: Iterable[str],
    include_globs: Iterable[str],
    exclude_globs: Iterable[str],
) -> list[Path]:
    """Find .npy inputs deterministically, excluding the output tree."""
    iterator = input_dir.rglob("*.npy") if recursive else input_dir.glob("*.npy")
    excluded_dir_names = set(exclude_dirs)
    includes = tuple(include_globs)
    excludes = tuple(exclude_globs)
    files: list[Path] = []

    for path in sorted(iterator):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if path_is_within(resolved, output_dir):
            continue
        relative = path.relative_to(input_dir).as_posix()
        if any(part in excluded_dir_names for part in path.relative_to(input_dir).parts[:-1]):
            continue
        if includes and not any(fnmatch.fnmatch(relative, pattern) for pattern in includes):
            continue
        if any(fnmatch.fnmatch(relative, pattern) for pattern in excludes):
            continue
        files.append(path)

    return files


def split_components(path: Path, input_dir: Path) -> set[str]:
    """Get path components below input_dir that can identify a split."""
    return {part.lower() for part in path.relative_to(input_dir).parts[:-1]}


def choose_fit_files(
    files: list[Path],
    input_dir: Path,
    requested_splits: list[str],
    global_stride: int,
) -> tuple[list[Path], list[str]]:
    """Resolve auto/all/split selection and apply the optional file stride."""
    if global_stride < 1:
        raise ValueError("--global-stride must be at least 1")

    requested = [item.lower() for item in requested_splits]
    available_splits = set().union(*(split_components(p, input_dir) for p in files))

    if requested == ["auto"]:
        selected_splits = ["train"] if "train" in available_splits else ["all"]
    elif "all" in requested:
        selected_splits = ["all"]
    else:
        selected_splits = requested

    if selected_splits == ["all"]:
        selected = files.copy()
    else:
        selected = [
            path
            for path in files
            if any(split in split_components(path, input_dir) for split in selected_splits)
        ]
        if not selected:
            raise ValueError(
                "No files matched the requested fit split(s): "
                f"{', '.join(selected_splits)}. Available folder names: "
                f"{', '.join(sorted(available_splits)) or '(none)'}"
            )

    selected = selected[::global_stride]
    if not selected:
        raise ValueError("No files remain for fitting after applying --global-stride")
    return selected, selected_splits


def load_array(path: Path) -> np.ndarray:
    """Load an array as a read-only memory map and reject unsafe dtypes."""
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f"Could not load {path}: {exc}") from exc
    if array.dtype.kind not in "biuf":
        raise TypeError(
            f"Unsupported dtype {array.dtype} in {path}; expected a real numeric array."
        )
    return array


def common_band_count(paths: list[Path], norm: str) -> int:
    """Validate the last-axis band count for global-per-band mode."""
    if norm != "global-per-band":
        return 1

    band_count: int | None = None
    for path in paths:
        array = load_array(path)
        if array.ndim == 0:
            raise ValueError(f"Per-band normalization cannot process scalar array: {path}")
        current = int(array.shape[-1])
        if current < 1:
            raise ValueError(f"Array has an empty last axis: {path}")
        if band_count is None:
            band_count = current
        elif current != band_count:
            raise ValueError(
                "All files must have the same final-axis band count for "
                f"global-per-band normalization; {path} has {current}, expected {band_count}."
            )
    return band_count or 1


def iter_flat_chunks(array: np.ndarray, chunk_elements: int, alignment: int):
    """Yield bounded, flat chunks; chunks align to channels when needed."""
    if alignment > 1:
        chunk_elements = max(alignment, (chunk_elements // alignment) * alignment)
    flat = array.flat
    for start in range(0, array.size, chunk_elements):
        stop = min(array.size, start + chunk_elements)
        # Always copy: float64 inputs may otherwise expose a read-only mmap view,
        # while non-finite handling below may replace values in this chunk.
        yield start, stop, np.asarray(flat[start:stop], dtype=np.float64).copy()


def _finite_values(
    values: np.ndarray,
    non_finite: str,
    path: Path,
    offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    if non_finite == "error" and not finite.all():
        bad_count = int((~finite).sum())
        raise ValueError(
            f"Found {bad_count} NaN/Inf value(s) in {path} near flat offset {offset}. "
            "Choose --non-finite ignore or --non-finite zero to handle them explicitly."
        )
    if non_finite == "zero":
        values[~finite] = 0.0
        finite = np.ones(values.shape, dtype=bool)
    elif non_finite == "ignore":
        values[~finite] = np.nan
    return values, finite


def compute_global_stats(
    files: list[Path],
    norm: str,
    percentile: float,
    non_finite: str,
    chunk_elements: int,
    max_percentile_samples: int,
) -> tuple[float | list[float], float | list[float], int, int]:
    """Compute exact extrema or bounded, evenly spaced percentile estimates."""
    per_band = norm == "global-per-band"
    bands = common_band_count(files, norm)
    total_values = 0
    total_finite = 0
    for path in files:
        array = load_array(path)
        total_values += int(array.size)

    if total_values == 0:
        raise ValueError("The selected fit files contain no array elements.")

    if per_band:
        mins = np.full(bands, np.inf, dtype=np.float64)
        maxs = np.full(bands, -np.inf, dtype=np.float64)
        total_rows = total_values // bands
        max_sample_rows = max(1, max_percentile_samples // bands)
        sample_stride = max(1, math.ceil(total_rows / max_sample_rows))
        global_row_offset = 0
        samples: list[np.ndarray] = []
    else:
        mins = np.array(np.inf, dtype=np.float64)
        maxs = np.array(-np.inf, dtype=np.float64)
        sample_stride = max(1, math.ceil(total_values / max_percentile_samples))
        global_value_offset = 0
        samples = []

    for file_index, path in enumerate(files, start=1):
        array = load_array(path)
        if array.size == 0:
            continue
        alignment = bands if per_band else 1
        if per_band and array.size % bands != 0:
            raise ValueError(f"Array size is not divisible by band count in {path}")

        print(f"[STATS {file_index}/{len(files)}] {path}")
        for start, stop, values in iter_flat_chunks(array, chunk_elements, alignment):
            values, finite = _finite_values(values, non_finite, path, start)

            if per_band:
                matrix = values.reshape(-1, bands)
                finite_matrix = finite.reshape(-1, bands)
                if percentile > 0:
                    first_row = (-global_row_offset) % sample_stride
                    sampled = matrix[first_row::sample_stride]
                    if non_finite == "ignore":
                        sampled = sampled.copy()
                        sampled[~np.isfinite(sampled)] = np.nan
                    if sampled.size:
                        samples.append(sampled.copy())
                else:
                    for band in range(bands):
                        band_values = matrix[:, band][finite_matrix[:, band]]
                        if band_values.size:
                            mins[band] = min(mins[band], float(band_values.min()))
                            maxs[band] = max(maxs[band], float(band_values.max()))
                global_row_offset += matrix.shape[0]
            else:
                if percentile > 0:
                    first_value = (-global_value_offset) % sample_stride
                    sampled = values[first_value::sample_stride]
                    if non_finite == "ignore":
                        sampled = sampled[np.isfinite(sampled)]
                    if sampled.size:
                        samples.append(sampled.copy())
                else:
                    valid = values[finite]
                    if valid.size:
                        mins = min(mins, float(valid.min()))
                        maxs = max(maxs, float(valid.max()))
                global_value_offset += values.size

            total_finite += int(finite.sum())

    if percentile > 0:
        if not samples:
            raise ValueError("No finite values were available for percentile statistics.")
        sample_data = np.concatenate(samples, axis=0)
        lower_percentile = 100.0 - percentile
        if per_band:
            finite_per_band = np.isfinite(sample_data).any(axis=0)
            if not finite_per_band.all():
                missing = np.flatnonzero(~finite_per_band).tolist()
                raise ValueError(
                    "No finite percentile samples for band(s): "
                    + ", ".join(map(str, missing))
                )
            mins = np.nanpercentile(sample_data, lower_percentile, axis=0)
            maxs = np.nanpercentile(sample_data, percentile, axis=0)
        else:
            if sample_data.size == 0:
                raise ValueError("No finite values were available for percentile statistics.")
            mins = float(np.percentile(sample_data, lower_percentile))
            maxs = float(np.percentile(sample_data, percentile))

    if total_finite == 0:
        raise ValueError("The selected fit files contain no finite numeric values.")

    if per_band:
        if not np.isfinite(mins).all() or not np.isfinite(maxs).all():
            raise ValueError("At least one band has no finite values in the fit data.")
        min_result: float | list[float] = mins.astype(float).tolist()
        max_result: float | list[float] = maxs.astype(float).tolist()
    else:
        if not np.isfinite(mins) or not np.isfinite(maxs):
            raise ValueError("No finite numeric values were found in the fit data.")
        min_result = float(mins)
        max_result = float(maxs)

    return min_result, max_result, total_values, total_finite


def scale_values(
    values: np.ndarray,
    minimum: float | list[float],
    maximum: float | list[float],
    norm: str,
    output_min: float,
    output_max: float,
    clip_output: bool,
    non_finite: str,
) -> np.ndarray:
    """Apply shared statistics to one numeric chunk as float64."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if non_finite == "error" and not finite.all():
        raise ValueError("Found a NaN/Inf value during output pass after stats fitting.")
    if non_finite == "zero":
        values = values.copy()
        values[~finite] = 0.0
        finite = np.ones(values.shape, dtype=bool)

    span_scale = output_max - output_min
    if norm == "global-per-band":
        mins = np.asarray(minimum, dtype=np.float64)
        maxs = np.asarray(maximum, dtype=np.float64)
        matrix = values.reshape(-1, mins.size)
        finite_matrix = finite.reshape(-1, mins.size)
        scaled = np.empty_like(matrix)
        spans = maxs - mins
        for band in range(mins.size):
            if spans[band] == 0:
                band_scaled = np.full(matrix.shape[0], output_min, dtype=np.float64)
            else:
                values_band = matrix[:, band]
                if clip_output:
                    values_band = np.clip(values_band, mins[band], maxs[band])
                magnitude = max(abs(mins[band]), abs(maxs[band]))
                if magnitude == 0:
                    position = np.zeros(values_band.shape, dtype=np.float64)
                else:
                    min_scaled = mins[band] / magnitude
                    max_scaled = maxs[band] / magnitude
                    position = (
                        values_band / magnitude - min_scaled
                    ) / (max_scaled - min_scaled)
                band_scaled = output_min + position * span_scale
            if clip_output:
                if non_finite == "ignore":
                    band_scaled[finite_matrix[:, band]] = np.clip(
                        band_scaled[finite_matrix[:, band]], output_min, output_max
                    )
                else:
                    band_scaled = np.clip(band_scaled, output_min, output_max)
            if non_finite == "ignore":
                band_scaled[~finite_matrix[:, band]] = matrix[~finite_matrix[:, band], band]
            scaled[:, band] = band_scaled
        return scaled.reshape(values.shape)

    minimum_value = float(minimum)
    maximum_value = float(maximum)
    span = maximum_value - minimum_value
    if span == 0:
        scaled = np.full(values.shape, output_min, dtype=np.float64)
    else:
        scale_values_for_math = values
        if clip_output:
            scale_values_for_math = np.clip(values, minimum_value, maximum_value)
        magnitude = max(abs(minimum_value), abs(maximum_value))
        if magnitude == 0:
            position = np.zeros(values.shape, dtype=np.float64)
        else:
            min_scaled = minimum_value / magnitude
            max_scaled = maximum_value / magnitude
            position = (scale_values_for_math / magnitude - min_scaled) / (
                max_scaled - min_scaled
            )
        scaled = output_min + position * span_scale
    if clip_output:
        if non_finite == "ignore":
            scaled[finite] = np.clip(scaled[finite], output_min, output_max)
        else:
            scaled = np.clip(scaled, output_min, output_max)
    if non_finite == "ignore":
        scaled[~finite] = values[~finite]
    return scaled


def normalize_file(
    source_path: Path,
    destination_path: Path,
    minimum: float | list[float],
    maximum: float | list[float],
    args: argparse.Namespace,
    chunk_elements: int,
    bands: int,
) -> None:
    """Normalize a single .npy via bounded chunks and atomically replace it."""
    source = load_array(source_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    if source.size == 0:
        np.save(destination_path, np.empty(source.shape, dtype=args.output_dtype))
        return

    temp_path = destination_path.with_name(
        f".{destination_path.name}.{os.getpid()}.tmp"
    )
    if temp_path.exists():
        temp_path.unlink()

    output = None
    try:
        output = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=np.dtype(args.output_dtype),
            shape=source.shape,
        )
        alignment = bands if args.norm == "global-per-band" else 1
        for start, stop, values in iter_flat_chunks(source, chunk_elements, alignment):
            normalized = scale_values(
                values,
                minimum,
                maximum,
                args.norm,
                args.range_min,
                args.range_max,
                args.clip_output,
                args.non_finite,
            )
            output.flat[start:stop] = normalized.astype(args.output_dtype, copy=False)
        output.flush()
        del output
        output = None
        os.replace(temp_path, destination_path)
    except Exception:
        if output is not None:
            output.flush()
            del output
        if temp_path.exists():
            temp_path.unlink()
        raise


def validate_finite_outputs(
    files: list[Path], chunk_elements: int, norm: str, bands: int
) -> None:
    """Catch NaN/Inf in every output input before creating any output files."""
    alignment = bands if norm == "global-per-band" else 1
    for file_index, path in enumerate(files, start=1):
        array = load_array(path)
        for start, _stop, values in iter_flat_chunks(array, chunk_elements, alignment):
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Found NaN/Inf in output input {path} near flat offset {start}; "
                    "choose --non-finite ignore or --non-finite zero to handle it."
                )
        print(f"[VALIDATED {file_index}/{len(files)}] {path}")


def limit_output_files(files: list[Path], input_dir: Path, samples: int | None) -> list[Path]:
    """Optionally cap files per recognized split; flat inputs get one cap."""
    if samples is None:
        return files
    if samples < 1:
        raise ValueError("--samples must be at least 1")

    split_names = {"train", "val", "validation", "test"}
    groups: dict[str, list[Path]] = {}
    for path in files:
        split = next(
            (
                part.lower()
                for part in path.relative_to(input_dir).parts[:-1]
                if part.lower() in split_names
            ),
            "__flat__",
        )
        groups.setdefault(split, []).append(path)
    selected = [path for group in groups.values() for path in group[:samples]]
    return sorted(selected)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize .npy files using one dataset-wide min/max (or optional "
            "dataset-wide per-band min/max), preserving the input folder layout."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True, help="Folder containing .npy inputs.")
    parser.add_argument(
        "--output-dir",
        "--save-dir-npy",
        dest="output_dir",
        default=None,
        help="Output folder. Defaults to a sibling named <input>_normalized.",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Search nested folders for .npy files and preserve their relative paths.",
    )
    parser.add_argument(
        "--norm",
        choices=("global", "global-per-band"),
        default="global",
        help="Scalar global min/max or global min/max independently for each last-axis band.",
    )
    parser.add_argument(
        "--fit-splits",
        "--global-splits",
        nargs="+",
        default=["auto"],
        metavar="SPLIT",
        help=(
            "Folders used to fit statistics. 'auto' uses train if present, "
            "otherwise all files; 'all' explicitly uses every file."
        ),
    )
    parser.add_argument(
        "--global-stride",
        type=int,
        default=1,
        help="Use every Nth sorted fit .npy file when computing global statistics.",
    )
    parser.add_argument(
        "--percentile",
        "--use-percentile",
        type=float,
        default=0.0,
        help=(
            "Optional symmetric percentile clipping, e.g. 99.9 uses 0.1th/99.9th "
            "percentiles. 0 means exact min/max. Percentiles use bounded sampling."
        ),
    )
    parser.add_argument(
        "--max-percentile-samples",
        type=int,
        default=DEFAULT_PERCENTILE_SAMPLES,
        help="Maximum approximate sample count used to estimate percentile bounds.",
    )
    parser.add_argument("--range-min", type=float, default=0.0, help="Lower output value.")
    parser.add_argument("--range-max", type=float, default=1.0, help="Upper output value.")
    parser.add_argument(
        "--clip-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clip normalized finite values to the requested output range.",
    )
    parser.add_argument(
        "--non-finite",
        choices=("error", "ignore", "zero"),
        default="error",
        help=(
            "NaN/Inf handling: error, ignore them for statistics and preserve them, "
            "or replace them with zero."
        ),
    )
    parser.add_argument(
        "--output-dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Floating point dtype written to normalized .npy files.",
    )
    parser.add_argument(
        "--chunk-mib",
        type=int,
        default=DEFAULT_CHUNK_MIB,
        help="Approximate maximum working chunk size in MiB.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional maximum number of output .npy files per split (stats still use the selected fit files).",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=list(DEFAULT_EXCLUDED_DIRS),
        help="Directory name to skip while searching; may be provided more than once.",
    )
    parser.add_argument(
        "--include-glob",
        action="append",
        default=[],
        help="Only include relative paths matching this glob; may be repeated.",
    )
    parser.add_argument(
        "--exclude-glob",
        action="append",
        default=[],
        help="Exclude relative paths matching this glob; may be repeated.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="List discovered inputs without writing files.")
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Path, Path]:
    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        parser.error(f"--input-dir does not exist or is not a directory: {input_dir}")

    if args.output_dir is None:
        output_dir = input_dir.parent / f"{input_dir.name}_normalized"
    else:
        output_dir = Path(args.output_dir).expanduser().resolve()

    if output_dir == input_dir:
        parser.error("--output-dir must differ from --input-dir to protect the source arrays.")
    if path_is_within(input_dir, output_dir):
        parser.error(
            "--output-dir cannot be an ancestor of --input-dir because output files could overwrite inputs."
        )
    if args.percentile != 0.0 and not (50.0 < args.percentile <= 100.0):
        parser.error("--percentile must be 0 (exact min/max) or greater than 50 and at most 100.")
    if args.range_max <= args.range_min:
        parser.error("--range-max must be greater than --range-min.")
    if args.global_stride < 1:
        parser.error("--global-stride must be at least 1.")
    if args.chunk_mib < 1:
        parser.error("--chunk-mib must be at least 1.")
    if args.max_percentile_samples < 1:
        parser.error("--max-percentile-samples must be at least 1.")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be at least 1.")
    if any(name.lower() == "auto" for name in args.fit_splits) and len(args.fit_splits) > 1:
        parser.error("Use --fit-splits auto by itself, or specify one or more split names.")
    return input_dir, output_dir


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    input_dir, output_dir = validate_args(args, parser)

    files = discover_npy_files(
        input_dir,
        args.recursive,
        output_dir,
        args.exclude_dir,
        args.include_glob,
        args.exclude_glob,
    )
    if not files:
        parser.error(f"No .npy files found under {input_dir} with the current search filters.")

    fit_files, fit_splits = choose_fit_files(files, input_dir, args.fit_splits, args.global_stride)
    output_files = limit_output_files(files, input_dir, args.samples)
    chunk_elements = max(1, args.chunk_mib * 1024 * 1024 // np.dtype(np.float64).itemsize)

    print("=" * 80)
    print("DATASET GLOBAL MIN-MAX NORMALIZATION")
    print("=" * 80)
    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Method          : {args.norm}")
    print(f"Fit folders     : {', '.join(fit_splits)}")
    print(f"Fit files       : {len(fit_files)}")
    print(f"Output files    : {len(output_files)}")
    print(f"Percentile      : {args.percentile or 'exact min/max'}")
    print(f"Target range    : [{args.range_min}, {args.range_max}]")
    print(f"Output dtype    : {args.output_dtype}")
    print("=" * 80)

    for source in output_files:
        print(f"[INPUT] {source.relative_to(input_dir)}")

    if args.dry_run:
        print("Dry run complete; no files were written.")
        return 0

    output_collisions = [
        output_dir / source.relative_to(input_dir)
        for source in output_files
        if (output_dir / source.relative_to(input_dir)).exists()
    ]
    metadata_path = output_dir / "normalization_stats.json"
    if metadata_path.exists() and not args.overwrite:
        output_collisions.append(metadata_path)
    if output_collisions and not args.overwrite:
        preview = "\n".join(str(path) for path in output_collisions[:10])
        more = "\n..." if len(output_collisions) > 10 else ""
        parser.error(
            f"{len(output_collisions)} output file(s) already exist. Use --overwrite to replace them.\n{preview}{more}"
        )

    started = time.time()
    bands = common_band_count(output_files, args.norm)
    if args.non_finite == "error":
        validate_finite_outputs(output_files, chunk_elements, args.norm, bands)
    minimum, maximum, total_values, total_finite = compute_global_stats(
        fit_files,
        args.norm,
        args.percentile,
        args.non_finite,
        chunk_elements,
        args.max_percentile_samples,
    )
    print(f"[STATS] min={minimum}")
    print(f"[STATS] max={maximum}")
    print(f"[STATS] values scanned={total_values:,}; finite/replaced={total_finite:,}")

    for index, source in enumerate(output_files, start=1):
        relative = source.relative_to(input_dir)
        destination = output_dir / relative
        print(f"[WRITE {index}/{len(output_files)}] {relative}")
        normalize_file(source, destination, minimum, maximum, args, chunk_elements, bands)

    metadata = {
        "method": args.norm,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "files_discovered": len(files),
        "fit_files": [str(path.relative_to(input_dir)) for path in fit_files],
        "output_files": [str(path.relative_to(input_dir)) for path in output_files],
        "fit_splits": fit_splits,
        "global_stride": args.global_stride,
        "percentile": args.percentile or None,
        "min": minimum,
        "max": maximum,
        "target_range": [args.range_min, args.range_max],
        "clip_output": args.clip_output,
        "non_finite": args.non_finite,
        "output_dtype": args.output_dtype,
        "chunk_mib": args.chunk_mib,
        "values_scanned": total_values,
        "finite_or_replaced_values": total_finite,
        "created_unix_time": time.time(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print(f"[METADATA] {metadata_path}")
    print(f"Completed in {(time.time() - started) / 60:.2f} min.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
