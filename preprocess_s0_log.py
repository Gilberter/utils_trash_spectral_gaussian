#!/usr/bin/env python3
"""Preprocess synthetic Stokes EXRs into S0-only, log-normalized NPY views.

The original EXRs are never modified. Each output view is float32 with shape
[height, width, wavelengths] and values in [0, 1]. One shared scene maximum is
used for every view and wavelength:

    normalized = log1p(max(S0, 0)) / log1p(scene_max)

The exact scene_max and transform are saved in scene_max.npy and
normalization.json. Invert a normalized value x with:

    S0 = expm1(x * log1p(scene_max))

Expected input layout:

    extracted_dir/<wavelength>/<split>/<view>.exr

Example:
    python preprocess_s0_log.py \
        --extracted-dir /data/hotdog/hotdog_extracted \
        --output-dir /data/hotdog/hotdog_s0_log \
        --s0-channel S0

sbatch cpu.sh /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/preprocess_s0_log.py \
    --extracted-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_extracted \
    --output-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_s0_log \
    --s0-channel S0 \
    --scale-per-split

sbatch cpu.sh /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/preprocess_s0_log.py \
    --extracted-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_extracted \
    --output-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/hotdog/hotdog_npy_s0_log \
    --s0-channel S0

sbatch cpu.sh /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/preprocess_s0_log.py \
  --real-extracted-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/david/david_extracted/exr \
  --real-output-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/david/david_npy_s0_log \
  --real-rgb-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/david/david_npy_s0_log_rgb \
  --real-save-npy \
  --real-save-rgb


sbatch cpu.sh  /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/preprocess_s0_log.py \
  --rgb-input-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_s0_log-split \
  --rgb-output-dir /storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_s0_log-split_rgb \
  --rgb-splits train val \
  --rgb-only
    
The script does two streaming passes over the EXRs: first to calculate one
shared maximum, then to write the transformed NPY files.
"""

import argparse
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import Imath
import numpy as np
import OpenEXR

from utils import (
    exr_sample_to_cube_real,
    save_cube_npy,
    save_rgb,
    stream_view_names_real,
)
from utils_color import spectrum_to_rgb

DEFAULT_SPLITS = ("train", "val", "test")


def wavelength_key(path: Path):
    """Sort numeric wavelength directories numerically, then other names."""
    try:
        return (0, int(path.name))
    except ValueError:
        return (1, path.name)


def view_key(path: Path):
    """Sort view_2 before view_10 when names have numeric suffixes."""
    match = re.search(r"(\d+)$", path.stem)
    return (0, int(match.group(1)), path.stem) if match else (1, path.stem)


def discover_wavelengths(extracted_dir: Path) -> list[Path]:
    wavelengths = sorted(
        (p for p in extracted_dir.iterdir() if p.is_dir()), key=wavelength_key
    )
    if not wavelengths:
        raise FileNotFoundError(f"No wavelength directories found in {extracted_dir}")
    return wavelengths


def find_s0_channel(channel_names: list[str], requested: str) -> str:
    """Resolve an exact or namespaced S0 channel; fail rather than guess."""
    if requested in channel_names:
        return requested

    requested_lower = requested.lower()
    matches = [
        name
        for name in channel_names
        if name.lower() == requested_lower
        or name.lower().endswith("." + requested_lower)
        or name.lower().endswith("/" + requested_lower)
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"Could not uniquely find S0 channel {requested!r}. "
        f"EXR channels are {channel_names}. Pass the exact channel name with "
        "--s0-channel. The script will not silently use channel index 0."
    )


def read_s0(exr_path: Path, requested_channel: str) -> np.ndarray:
    """Read a single named EXR channel as float32, honoring its data window."""
    exr = OpenEXR.InputFile(str(exr_path))
    try:
        header = exr.header()
        channel_names = list(header["channels"].keys())
        channel_name = find_s0_channel(channel_names, requested_channel)

        window = header["dataWindow"]
        width = window.max.x - window.min.x + 1
        height = window.max.y - window.min.y + 1
        float_type = Imath.PixelType(Imath.PixelType.FLOAT)
        values = np.frombuffer(exr.channel(channel_name, float_type), dtype=np.float32)
        if values.size != height * width:
            raise ValueError(
                f"Unexpected channel size in {exr_path}: got {values.size}, "
                f"expected {height * width}"
            )
        image = values.reshape(height, width).copy()
    finally:
        exr.close()

    if not np.isfinite(image).all():
        bad = int(image.size - np.isfinite(image).sum())
        raise ValueError(f"{exr_path} contains {bad} NaN or infinite S0 values")
    return image


def discover_views(wavelengths: list[Path], split: str) -> list[str]:
    """Get view names from the first wavelength and verify all bands exist."""
    first_dir = wavelengths[0] / split
    if not first_dir.is_dir():
        return []

    files = sorted(first_dir.glob("*.exr"), key=view_key)
    names = [p.name for p in files]
    if not names:
        return []

    for wavelength_dir in wavelengths[1:]:
        band_dir = wavelength_dir / split
        missing = [name for name in names if not (band_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{wavelength_dir.name}/{split} is missing {len(missing)} views; "
                f"first missing file: {missing[0]}"
            )
    return names


def iter_exr_paths(wavelengths: list[Path], split: str, view_name: str):
    for wavelength_dir in wavelengths:
        yield wavelength_dir / split / view_name


def calculate_scene_max(
    wavelengths: list[Path],
    views_by_split: dict[str, list[str]],
    splits: tuple[str, ...],
    s0_channel: str,
) -> tuple[float, dict]:
    """Stream all selected files and calculate the maximum nonnegative S0."""
    scene_max = 0.0
    negative_values = 0
    total_values = 0
    files_scanned = 0

    for split in splits:
        for view_index, view_name in enumerate(views_by_split[split], start=1):
            for exr_path in iter_exr_paths(wavelengths, split, view_name):
                image = read_s0(exr_path, s0_channel)
                scene_max = max(scene_max, float(image.max(initial=0.0)))
                negative_values += int(np.count_nonzero(image < 0.0))
                total_values += int(image.size)
                files_scanned += 1

            print(
                f"[scale] {split}: {view_index}/{len(views_by_split[split])} "
                f"views | current S0 max={scene_max:.9g}",
                end="\r",
                flush=True,
            )
        if views_by_split[split]:
            print()

    if not math.isfinite(scene_max) or scene_max <= 0.0:
        raise ValueError(
            f"Scene maximum must be finite and positive; got {scene_max}. "
            "Check the selected EXR channel."
        )

    diagnostics = {
        "files_scanned_for_scale": files_scanned,
        "raw_negative_value_count": negative_values,
        "raw_value_count": total_values,
        "raw_negative_fraction": negative_values / total_values
        if total_values
        else 0.0,
    }
    return scene_max, diagnostics


def preprocess(args):
    if args.rgb_input_dir:
        rgb_input_dir = Path(args.rgb_input_dir).expanduser().resolve()
        rgb_output_dir = Path(args.rgb_output_dir).expanduser().resolve()
        for split in args.rgb_splits:
            for npy_path in sorted((rgb_input_dir / split).glob("*.npy")):
                cube = np.load(npy_path)
                rgb = spectrum_to_rgb(cube, start=450, end=650, bands=cube.shape[-1])
                save_rgb(rgb, str(rgb_output_dir / split), npy_path.stem)
        print(f"RGB images saved under: {rgb_output_dir}")
        if args.rgb_only:
            return

    if args.real_extracted_dir:
        real_root = Path(args.real_extracted_dir).expanduser().resolve()
        output_dir = Path(args.real_output_dir).expanduser().resolve()
        if not real_root.is_dir():
            raise FileNotFoundError(
                f"Real extracted directory does not exist: {real_root}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        rgb_dir = (
            Path(args.real_rgb_dir).expanduser().resolve()
            if args.real_rgb_dir
            else None
        )
        view_names = stream_view_names_real(str(real_root), args.samples)
        if not view_names:
            raise ValueError(f"No real-data views found in {real_root}")

        # Match synthetic preprocessing: one shared raw S0 maximum for all
        # selected views and wavelengths, then log1p normalization.
        scene_max = 0.0
        raw_negative_count = 0
        raw_value_count = 0
        for index, view_name in enumerate(view_names, start=1):
            cube = exr_sample_to_cube_real(str(real_root / view_name))
            if not np.isfinite(cube).all():
                raise ValueError(f"Non-finite S0 values in real view {view_name}")
            scene_max = max(scene_max, float(cube.max(initial=0.0)))
            raw_negative_count += int(np.count_nonzero(cube < 0.0))
            raw_value_count += int(cube.size)
            print(
                f"[scale] {index}/{len(view_names)}: {view_name}", end="\r", flush=True
            )
        if not math.isfinite(scene_max) or scene_max <= 0.0:
            raise ValueError(
                f"Real-data shared S0 maximum must be positive; got {scene_max}"
            )
        log_denominator = float(np.log1p(scene_max))
        np.save(output_dir / "scene_max.npy", np.asarray(scene_max, dtype=np.float64))
        metadata = {
            "format_version": 1,
            "created_utc": datetime.now(UTC).isoformat(),
            "source_extracted_dir": str(real_root),
            "source_quantity": "S0 per wavelength, from channel 0",
            "views": view_names,
            "view_count": len(view_names),
            "normalization": "log1p(max(S0, 0)) / log1p(scene_max)",
            "inverse": "expm1(normalized * log1p(scene_max))",
            "scene_max": scene_max,
            "log_denominator": log_denominator,
            "negative_values": "clamped to zero before log1p; raw EXRs unchanged",
            "diagnostics": {
                "raw_negative_value_count": raw_negative_count,
                "raw_value_count": raw_value_count,
                "raw_negative_fraction": raw_negative_count / raw_value_count,
            },
        }
        (output_dir / "normalization.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        for index, view_name in enumerate(view_names, start=1):
            cube = exr_sample_to_cube_real(str(real_root / view_name))
            cube_norm = (np.log1p(np.maximum(cube, 0.0)) / log_denominator).astype(
                np.float32, copy=False
            )
            if args.real_save_npy:
                save_cube_npy(cube_norm, str(output_dir), view_name)
            if args.real_save_rgb:
                if rgb_dir is None:
                    raise ValueError("--real-rgb-dir is required with --real-save-rgb")
                rgb = spectrum_to_rgb(cube_norm)
                save_rgb(rgb, str(rgb_dir), view_name)
            print(f"[real] {index}/{len(view_names)}: {view_name}")
        (output_dir / "info.txt").write_text(
            f"Normalization method used: log1p(max(S0, 0)) / log1p(scene_max)\n"
            f"Shared scene_max: {scene_max:.9g}\n",
            encoding="utf-8",
        )
        return

    extracted_dir = Path(args.extracted_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not extracted_dir.is_dir():
        raise FileNotFoundError(
            f"Input extracted directory does not exist: {extracted_dir}"
        )
    if extracted_dir == output_dir or extracted_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the input EXR directory")

    wavelengths = discover_wavelengths(extracted_dir)
    splits = tuple(args.splits)
    views_by_split = {split: discover_views(wavelengths, split) for split in splits}
    if not any(views_by_split.values()):
        raise ValueError(f"No EXR views found under {extracted_dir} for {splits}")

    print(f"Input: {extracted_dir}")
    print(f"Output: {output_dir}")
    print(f"Wavelength bands: {len(wavelengths)}")
    print(f"Splits used for shared scale: {', '.join(splits)}")
    print("Views: " + ", ".join(f"{k}={len(v)}" for k, v in views_by_split.items()))

    if args.scale_per_split:
        split_maxima = {
            split: calculate_scene_max(
                wavelengths, views_by_split, (split,), args.s0_channel
            )[0]
            for split in splits
            if views_by_split[split]
        }
        scene_max = max(split_maxima.values())
        diagnostics = {"scale_per_split": True}
        print(
            "Raw S0 maximum by split: "
            + ", ".join(f"{k}={v:.9g}" for k, v in split_maxima.items())
        )
    else:
        scene_max, diagnostics = calculate_scene_max(
            wavelengths, views_by_split, splits, args.s0_channel
        )
        split_maxima = {split: scene_max for split in splits if views_by_split[split]}
        print(f"Shared raw S0 maximum: {scene_max:.9g}")
    log_denominator = float(np.log1p(scene_max))
    if diagnostics["raw_negative_value_count"]:
        print(
            "Warning: negative S0 samples will be mapped to zero before log1p "
            f"({diagnostics['raw_negative_value_count']} samples, "
            f"{diagnostics['raw_negative_fraction']:.6%})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    # A standalone scalar NPY can be loaded without parsing JSON.
    np.save(output_dir / "scene_max.npy", np.asarray(scene_max, dtype=np.float64))

    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "source_extracted_dir": str(extracted_dir),
        "output_dir": str(output_dir),
        "source_channel": args.s0_channel,
        "source_channel_policy": "named channel; no positional fallback",
        "source_quantity": "S0 per wavelength",
        "wavelengths": [p.name for p in wavelengths],
        "wavelength_count": len(wavelengths),
        "splits": {split: views_by_split[split] for split in splits},
        "scale_splits": list(splits),
        "normalization": "log1p(max(S0, 0)) / log1p(scene_max_for_split)"
        if args.scale_per_split
        else "log1p(max(S0, 0)) / log1p(scene_max)",
        "inverse": "expm1(normalized * log1p(scene_max_for_split))"
        if args.scale_per_split
        else "expm1(normalized * log1p(scene_max))",
        "scene_max": scene_max,
        "scene_max_by_split": split_maxima,
        "scale_per_split": args.scale_per_split,
        "log_denominator": log_denominator,
        "negative_values": "clamped to zero before log1p; raw EXRs unchanged",
        "output_dtype": "float32",
        "output_shape": "[height, width, wavelength_count]",
        "diagnostics": diagnostics,
    }
    metadata_path = output_dir / "normalization.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    for split in splits:
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        view_names = views_by_split[split]
        split_log_denominator = float(np.log1p(split_maxima[split]))
        for view_index, view_name in enumerate(view_names, start=1):
            bands = []
            expected_shape = None
            for exr_path in iter_exr_paths(wavelengths, split, view_name):
                image = read_s0(exr_path, args.s0_channel)
                if expected_shape is None:
                    expected_shape = image.shape
                elif image.shape != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {view_name}: {exr_path} has "
                        f"{image.shape}, expected {expected_shape}"
                    )
                # Keep the EXR/cache untouched; clamp negatives only in this
                # bounded model-facing training representation.
                transformed = np.log1p(np.maximum(image, 0.0)) / split_log_denominator
                bands.append(transformed.astype(np.float32, copy=False))

            cube = np.stack(bands, axis=-1).astype(np.float32, copy=False)
            if not np.isfinite(cube).all():
                raise ValueError(
                    f"Non-finite normalized values for {split}/{view_name}"
                )
            # The shared maximum includes every selected split and wavelength.
            # Permit only float-rounding noise at the endpoints.
            if cube.min() < -1e-6 or cube.max() > 1.0 + 1e-6:
                raise ValueError(
                    f"Normalized values out of [0,1] for {split}/{view_name}: "
                    f"[{cube.min()}, {cube.max()}]"
                )
            np.save(split_dir / f"{Path(view_name).stem}.npy", cube)
            if view_index % args.progress_every == 0 or view_index == len(view_names):
                print(f"[write] {split}: {view_index}/{len(view_names)} views")

    print(f"Done. Scene scale: {output_dir / 'scene_max.npy'}")
    print(f"Metadata: {metadata_path}")
    print(f"Normalized arrays: {output_dir}/<split>/<view>.npy")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract S0 from synthetic EXRs and write shared-scale log NPYs."
    )
    # Supply your paths here or pass them on the command line; no machine-
    # specific input/output locations are assumed.
    parser.add_argument(
        "--extracted-dir",
        required=False,
        help="Directory containing wavelength/<split>/<view>.exr folders.",
    )
    parser.add_argument(
        "--output-dir",
        required=False,
        help="Destination directory for split NPYs and normalization metadata.",
    )
    parser.add_argument(
        "--s0-channel",
        default="S0",
        help="Exact EXR S0 channel name (default: S0).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Splits included in the shared maximum; default: train val test.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print output progress every N views (default: 10).",
    )
    parser.add_argument(
        "--scale-per-split",
        action="store_true",
        help="Use separate maximum values for train, val, and other splits.",
    )
    parser.add_argument("--rgb-input-dir")
    parser.add_argument("--rgb-output-dir")
    parser.add_argument("--rgb-splits", nargs="+", default=["train", "val"])
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument(
        "--real-extracted-dir",
        help="Real layout: extracted/exr/<view>/<wavelength>.exr",
    )
    parser.add_argument("--real-output-dir")
    parser.add_argument("--real-rgb-dir")
    parser.add_argument(
        "--real-norm", choices=["min-max", "log", "clamp", "svn"], default="min-max"
    )
    parser.add_argument("--samples", type=int)
    parser.add_argument("--use-percentile", type=float, default=0.0)
    parser.add_argument("--real-save-npy", action="store_true")
    parser.add_argument("--real-save-rgb", action="store_true")
    return parser


if __name__ == "__main__":
    cli_args = build_parser().parse_args()
    if cli_args.progress_every < 1:
        raise SystemExit("--progress-every must be at least 1")
    preprocess(cli_args)
