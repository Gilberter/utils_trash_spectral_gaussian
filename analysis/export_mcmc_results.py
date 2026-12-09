#!/usr/bin/env python3
"""Export each MCMC experiment's config and final validation metrics to CSV.

Usage:
    python export_mcmc_results.py
    python export_mcmc_results.py --root /storage/.../all_results_HSI
    python export_mcmc_results.py --root /path/to/scene/mcmc --output results.csv

The ranked CSV includes final-checkpoint min/max ranges for endmembers, learned
psi SH coefficients, and learned specular parameters. It is accompanied by
*_factor_analysis.csv, *_config_groups.csv, and an .md report with the highest
PSNR runs and strongest config associations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("/storage/cvail01-disk01/all_results_HSI")
FALLBACK_OUTPUT_ROOT = Path("/home/hensemberk/all_results_HSI")


def fallback_output_path(root: Path, filename: str) -> Path:
    """Mirror the input path below all_results_HSI in the home fallback."""
    parts = root.parts
    try:
        marker = parts.index("all_results_HSI")
    except ValueError:
        return FALLBACK_OUTPUT_ROOT / filename
    return FALLBACK_OUTPUT_ROOT.joinpath(*parts[marker + 1 :], filename)

ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RUN_DIR_RE = re.compile(r"run_\d+")
METRICS_FILE_RE = re.compile(r"val_step0*(\d+)_metrics\.json")
CHECKPOINT_FILE_RE = re.compile(r"ckpt_step_0*(\d+)\.pt")


def parse_config(path: Path) -> dict[str, str]:
    """Read `Key: Value` config lines, retaining section names in column names."""
    values: dict[str, str] = {}
    section = ""

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_ESCAPE.sub("", raw_line).strip()
        if not line or set(line) <= {"-", "="}:
            continue

        # Config section labels are formatted as "- Data", "- Spectral", etc.
        if line.startswith("- ") and ":" not in line:
            section = line[2:].strip()
            continue

        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lstrip("- ").strip()
        value = value.strip()
        if not key:
            continue

        # Prefixing with the section keeps repeated names (for example LR)
        # distinct while preserving names for simpler one-off configs.
        column = f"config.{section}.{key}" if section else f"config.{key}"
        values[column] = value

    return values


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested JSON metrics into CSV columns, labeling per-image values."""
    flattened: dict[str, Any] = {}

    def add(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                add(f"{prefix}.{key}" if prefix else str(key), child)
        elif isinstance(value, list):
            if prefix == "per_image":
                for item in value:
                    if isinstance(item, dict):
                        image = str(item.get("image", "image")).replace("/", "_")
                        for key, child in item.items():
                            if key != "image":
                                add(f"metrics.per_image.{image}.{key}", child)
            else:
                flattened[f"metrics.{prefix}"] = json.dumps(value, ensure_ascii=False)
        else:
            flattened[f"metrics.{prefix}"] = value

    add("", metrics)
    return flattened


def final_metrics_file(run_dir: Path, expected_steps: set[int]) -> tuple[int, Path] | None:
    """Find a final validation file, accepting zero-padded step numbers."""
    metrics_dir = run_dir / "metrics"
    try:
        best: tuple[int, Path] | None = None
        with os.scandir(metrics_dir) as entries:
            for entry in entries:
                match = METRICS_FILE_RE.fullmatch(entry.name)
                if match is None:
                    continue
                step = int(match.group(1))
                if step not in expected_steps or not entry.is_file():
                    continue
                if best is None or step > best[0]:
                    best = (step, metrics_dir / entry.name)
        return best
    except OSError:
        return None


def final_checkpoint_file(run_dir: Path) -> tuple[int, Path] | None:
    """Return the checkpoint with the greatest saved training step."""
    ckpt_dir = run_dir / "ckpts"
    try:
        best: tuple[int, Path] | None = None
        with os.scandir(ckpt_dir) as entries:
            for entry in entries:
                match = CHECKPOINT_FILE_RE.fullmatch(entry.name)
                if match is None or not entry.is_file():
                    continue
                step = int(match.group(1))
                if best is None or step > best[0]:
                    best = (step, ckpt_dir / entry.name)
        return best
    except OSError:
        return None


def discover_mcmc_roots(root: Path) -> list[Path]:
    """Find MCMC folders in a results tree without walking result artifacts."""
    if not root.is_dir():
        return []
    if root.name == "mcmc" or any(
        child.is_dir() and RUN_DIR_RE.fullmatch(child.name)
        for child in root.iterdir()
    ):
        return [root]

    candidates: set[Path] = set()
    direct = root / "mcmc"
    if direct.is_dir():
        candidates.add(direct)

    try:
        first_level = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        return []
    for first in first_level:
        if first.name.endswith("-unmixing"):
            mcmc = first / "mcmc"
            if mcmc.is_dir():
                candidates.add(mcmc)
            continue
        # Scene results roots contain one unmixing directory per scene.
        if not first.name.endswith("-results"):
            continue
        try:
            second_level = sorted(path for path in first.iterdir() if path.is_dir())
        except OSError:
            continue
        for second in second_level:
            if second.name.endswith("-unmixing") and (second / "mcmc").is_dir():
                candidates.add(second / "mcmc")
    return sorted(candidates)


def iter_run_dirs(root: Path):
    """Yield run folders from one MCMC root or all scene roots beneath root."""
    for mcmc_root in discover_mcmc_roots(root):
        try:
            run_dirs = sorted(
                path for path in mcmc_root.iterdir()
                if path.is_dir() and RUN_DIR_RE.fullmatch(path.name)
            )
        except OSError:
            continue
        for run_dir in run_dirs:
            if (run_dir / "config.txt").is_file():
                yield mcmc_root, run_dir


def show_progress(current: int, total: int, *, status: str = "") -> None:
    """Show scan progress in a terminal, or concise updates in batch logs."""
    if total <= 0:
        return
    percent = current / total
    if sys.stderr.isatty():
        width = 32
        filled = round(width * percent)
        bar = "#" * filled + "-" * (width - filled)
        message = f"\rRuns [{bar}] {current}/{total} ({percent:.0%})"
        if status:
            message += f" {status}"
        sys.stderr.write(message)
        if current >= total:
            sys.stderr.write("\n")
        sys.stderr.flush()
    else:
        print(f"Run scan: {current}/{total} ({percent:.0%}) {status}".rstrip(), file=sys.stderr, flush=True)


def configured_max_steps(config: dict[str, str]) -> int:
    for key, value in config.items():
        if key.endswith(".Max Steps") or key == "config.Max Steps":
            try:
                steps = int(float(value))
            except (TypeError, ValueError):
                break
            if steps > 0:
                return steps
            break
    # Older configs may not record Max Steps; existing exporter convention is
    # a final training step of 29999 and final evaluation at 29999 or 30000.
    return 30000


def tensor_range(value: Any, *, sigmoid: bool = False) -> tuple[float | None, float | None]:
    try:
        import torch
    except ImportError:
        return None, None
    if not torch.is_tensor(value) or value.numel() == 0:
        return None, None

    values = value.detach().reshape(-1)
    if not values.is_floating_point():
        values = values.float()

    minimum = maximum = None
    chunk_size = 4_000_000
    for start in range(0, values.numel(), chunk_size):
        chunk = values[start:start + chunk_size]
        lo, hi = torch.aminmax(chunk)
        if not (torch.isfinite(lo) and torch.isfinite(hi)):
            # Rare path: NaN/inf present, so filter them out.
            chunk = chunk[torch.isfinite(chunk)]
            if not chunk.numel():
                continue
            lo, hi = torch.aminmax(chunk)
        lo, hi = float(lo), float(hi)
        minimum = lo if minimum is None else min(minimum, lo)
        maximum = hi if maximum is None else max(maximum, hi)

    if sigmoid and minimum is not None:
        minimum = 1.0 / (1.0 + math.exp(-minimum))
        maximum = 1.0 / (1.0 + math.exp(-maximum))
    return minimum, maximum


def checkpoint_stats(run_dir: Path, checkpoint_path: Path | None = None) -> dict[str, Any]:
    """Summarize final learned endmember, psi, and specular parameters."""
    if checkpoint_path is None:
        checkpoint_info = final_checkpoint_file(run_dir)
        checkpoint_path = checkpoint_info[1] if checkpoint_info else None
    if checkpoint_path is None:
        return {"checkpoint_stats_error": "No ckpts/ckpt_step_*.pt found"}

    try:
        import torch

        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True, mmap=True
        )
    except Exception as exc:
        return {
            "checkpoint_file": str(checkpoint_path),
            "checkpoint_stats_error": f"{type(exc).__name__}: {exc}",
        }

    row: dict[str, Any] = {
        "checkpoint_file": str(checkpoint_path),
        "checkpoint_step": checkpoint.get("step"),
    }

    def put_range(prefix: str, value: Any, *, sigmoid: bool = False) -> None:
        minimum, maximum = tensor_range(value, sigmoid=sigmoid)
        row[f"{prefix}_min"] = minimum
        row[f"{prefix}_max"] = maximum

    put_range("endmembers", checkpoint.get("endmembers"), sigmoid=True)
    splats = checkpoint.get("splats")
    if isinstance(splats, dict):
        # `scaling` stores learned SH coefficients for psi, not rendered psi.
        put_range("psi_sh_coeff", splats.get("scaling"))
        # In DI runs shN is the local specular branch (or its scalar gate).
        put_range("specular_sh_coeff", splats.get("shN"))
        put_range("specular_latent", splats.get("latent"))
    put_range("specular_global_basis", checkpoint.get("specular_global"))

    spec_ranges = [
        (row.get("specular_sh_coeff_min"), row.get("specular_sh_coeff_max")),
        (row.get("specular_latent_min"), row.get("specular_latent_max")),
        (row.get("specular_global_basis_min"), row.get("specular_global_basis_max")),
    ]
    minima = [minimum for minimum, _ in spec_ranges if minimum is not None]
    maxima = [maximum for _, maximum in spec_ranges if maximum is not None]
    row["specular_parameters_min"] = min(minima) if minima else None
    row["specular_parameters_max"] = max(maxima) if maxima else None
    if not any(value is not None for value in (
        row.get("specular_sh_coeff_min"),
        row.get("specular_latent_min"),
        row.get("specular_global_basis_min"),
    )):
        row["specular_parameters_min"] = ""
        row["specular_parameters_max"] = ""

    return row


def build_row(root: Path, mcmc_root: Path, run_dir: Path, use_ckpt: bool, cache: dict):
    config_path = run_dir / "config.txt"
    config = parse_config(config_path)
    max_steps = configured_max_steps(config)
    expected_final_steps = {max_steps - 1, max_steps}
    checkpoint_info = final_checkpoint_file(run_dir)
    metrics_info = final_metrics_file(run_dir, expected_final_steps)
    if checkpoint_info is None or checkpoint_info[0] < max_steps - 1 or metrics_info is None:
        return None
    checkpoint_step, checkpoint_path = checkpoint_info
    metrics_step, metrics_path = metrics_info
    try:
        run_id = run_dir.relative_to(root).as_posix()
    except ValueError:
        run_id = run_dir.as_posix()

    row: dict[str, Any] = {
        "run": run_dir.name, "run_id": run_id,
        "scene": config.get("config.Data.Scene Name", ""),
        "mcmc_root": mcmc_root.as_posix(), "max_steps": max_steps,
        "completed_checkpoint_step": checkpoint_step,
        "final_validation_step": metrics_step, "config_path": str(config_path),
    }
    row.update(config)
    if use_ckpt:
        row.update(cached_checkpoint_stats(run_dir, checkpoint_path, cache))
    row["metrics_file"] = str(metrics_path)
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if isinstance(metrics, dict):
            row.update(flatten_metrics(metrics))
    except (OSError, json.JSONDecodeError) as exc:
        row["metrics_error"] = str(exc)
    return row


def collect(root: Path, workers: int = 8, use_ckpt: bool = True, cache_path: Path | None = None):
    print("Discovering MCMC run folders...", file=sys.stderr, flush=True)
    run_dirs = list(iter_run_dirs(root))
    total = len(run_dirs)
    if total == 0:
        print("No run folders found.", file=sys.stderr, flush=True)
        return [], 0, 0

    cache = load_cache(cache_path)
    rows, skipped = [], 0
    log_interval = max(1, total // 20)
    show_progress(0, total, status="starting")
    # Bound queued work for very large experiment trees. This keeps memory use
    # predictable while preserving the stable run order of the previous map.
    batch_size = max(1, workers * 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, total, batch_size):
            batch = run_dirs[offset : offset + batch_size]
            futures = pool.map(
                lambda item: build_row(root, item[0], item[1], use_ckpt, cache),
                batch,
            )
            for row in futures:
                if row is None:
                    skipped += 1
                else:
                    rows.append(row)
                index = len(rows) + skipped
                if index % log_interval == 0 or index == total:
                    show_progress(index, total, status="scanned")
    save_cache(cache_path, cache)
    return rows, total, skipped


def load_cache(path: Path | None) -> dict:
    if path and path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            return cached if isinstance(cached, dict) else {}
        except (OSError, json.JSONDecodeError):
            pass
    return {}

def save_cache(path: Path | None, cache: dict) -> None:
    if path:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache), encoding="utf-8")
        except OSError as exc:
            print(f"Could not save cache: {exc}", file=sys.stderr)

def cached_checkpoint_stats(run_dir: Path, ckpt_path: Path, cache: dict) -> dict[str, Any]:
    st = ckpt_path.stat()
    sig = [st.st_size, st.st_mtime_ns]
    key = str(ckpt_path)
    hit = cache.get(key)
    if isinstance(hit, dict) and hit.get("sig") == sig and isinstance(hit.get("stats"), dict):
        return dict(hit["stats"])
    stats = checkpoint_stats(run_dir, ckpt_path)
    if "checkpoint_stats_error" not in stats:
        cache[key] = {"sig": sig, "stats": stats}
    return stats

def iter_all_jsonl_metrics(root: Path):
    """Yield every record from each run's metrics/logs/metrics.jsonl file."""
    for mcmc_root, run_dir in iter_run_dirs(root):
        metrics_path = run_dir / "metrics" / "logs" / "metrics.jsonl"
        if not metrics_path.is_file():
            continue
        try:
            with metrics_path.open(encoding="utf-8") as metrics_file:
                for line_number, raw_line in enumerate(metrics_file, start=1):
                    if not raw_line.strip():
                        continue
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        yield {
                            "run": run_dir.name,
                            "run_id": run_dir.relative_to(root).as_posix(),
                            "metrics_jsonl_file": str(metrics_path),
                            "metrics_jsonl_line": line_number,
                            "metrics_jsonl_error": str(exc),
                            "metrics_jsonl_raw": raw_line.rstrip("\r\n"),
                        }
                        continue

                    row: dict[str, Any] = {
                        "run": run_dir.name,
                        "run_id": run_dir.relative_to(root).as_posix(),
                        "metrics_jsonl_file": str(metrics_path),
                        "metrics_jsonl_line": line_number,
                    }
                    if isinstance(record, dict):
                        for key, value in flatten_jsonl_record(record).items():
                            # Keep source keys intact beneath a clear namespace.
                            row[f"jsonl.{key}"] = value
                    else:
                        row["jsonl.value"] = json.dumps(record, ensure_ascii=False)
                    yield row
        except OSError as exc:
            yield {
                "run": run_dir.name,
                "run_id": run_dir.relative_to(root).as_posix(),
                "metrics_jsonl_file": str(metrics_path),
                "metrics_jsonl_error": str(exc),
            }


def write_jsonl_metrics_csv(path: Path, root: Path) -> int:
    """Write JSONL records without retaining all rows in memory.

    Read twice because CSV requires a stable header while records may have
    different metric keys. Only the set of column names is kept in memory.
    """
    columns = ["run", "run_id", "metrics_jsonl_file", "metrics_jsonl_line"]
    seen = set(columns)
    for row in iter_all_jsonl_metrics(root):
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)

    count = 0
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in iter_all_jsonl_metrics(root):
            writer.writerow(row)
            count += 1
    return count


def flatten_jsonl_record(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested objects while retaining arrays and scalar values losslessly."""
    flattened: dict[str, Any] = {}

    def add(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            if not value:
                flattened[prefix] = "{}"
            for key, child in value.items():
                add(f"{prefix}.{key}" if prefix else str(key), child)
        elif isinstance(value, (list, tuple)):
            flattened[prefix] = json.dumps(value, ensure_ascii=False)
        else:
            flattened[prefix] = value

    add("", record)
    return flattened


def numeric(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", ""))
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def is_metadata_config(key: str) -> bool:
    """Exclude run identity and machine paths from config-effect summaries."""
    lowered = key.lower()
    return any(
        token in lowered
        for token in (
            "directory", "path", "output dir", "checkpoint dir", "start time",
            "end time", "scene name",
        )
    )


def config_signature(row: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Config identity for grouping repeated settings; omit run-specific fields."""
    ignored = ("seed", "directory", "path", "output dir", "checkpoint dir", "start time", "end time")
    return tuple(
        sorted(
            (key, str(value))
            for key, value in row.items()
            if key.startswith("config.")
            and value not in (None, "")
            and not any(token in key.lower() for token in ignored)
        )
    )


def standard_deviation(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return sum(x * y for x, y in zip(dx, dy)) / denom if denom else None


def quartile_level(value: float, cuts: tuple[float, float, float]) -> str:
    q1, q2, q3 = cuts
    if value <= q1:
        return f"Q1 (≤ {q1:.6g})"
    if value <= q2:
        return f"Q2 ({q1:.6g}–{q2:.6g})"
    if value <= q3:
        return f"Q3 ({q2:.6g}–{q3:.6g})"
    return f"Q4 (> {q3:.6g})"


def summarize_config_factors(
    rows: list[dict[str, Any]], min_group_size: int = 2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize PSNR by config value and rank each field's association."""
    usable = [row for row in rows if numeric(row.get("metrics.psnr_mean")) is not None]
    if len(usable) < 2:
        return [], []

    psnrs = [float(numeric(row["metrics.psnr_mean"])) for row in usable]
    overall_mean = statistics.mean(psnrs)
    fields = sorted(
        {
            key
            for row in usable
            for key in row
            if key.startswith("config.") and not is_metadata_config(key)
        }
    )
    detail_rows: list[dict[str, Any]] = []
    association_rows: list[dict[str, Any]] = []

    for field in fields:
        observations = [
            (row.get(field), float(numeric(row.get("metrics.psnr_mean"))))
            for row in usable
            if row.get(field) not in (None, "")
        ]
        if len(observations) < 2:
            continue

        parsed = [numeric(value) for value, _ in observations]
        is_numeric = all(value is not None for value in parsed)
        if is_numeric:
            values = [float(value) for value in parsed]
            unique_values = sorted(set(values))
            if len(unique_values) < 2:
                continue
            if len(unique_values) > 8:
                ordered = sorted(values)
                cuts = tuple(
                    ordered[min(len(ordered) - 1, int((len(ordered) - 1) * q))]
                    for q in (0.25, 0.50, 0.75)
                )
                levels = [quartile_level(value, cuts) for value in values]
                grouping = "quartile bin"
            else:
                levels = [f"{value:g}" for value in values]
                grouping = "value"
            association_type = "Pearson r"
            association = pearson(values, [score for _, score in observations])
        else:
            distinct = sorted({str(value) for value, _ in observations})
            if len(distinct) < 2 or len(distinct) > 12:
                continue
            levels = [str(value) for value, _ in observations]
            grouping = "value"
            association_type = "eta²"
            total_ss = sum((score - overall_mean) ** 2 for _, score in observations)
            by_level: dict[str, list[float]] = {}
            for level, (_, score) in zip(levels, observations):
                by_level.setdefault(level, []).append(score)
            between_ss = sum(
                len(scores) * (statistics.mean(scores) - overall_mean) ** 2
                for scores in by_level.values()
            )
            association = between_ss / total_ss if total_ss else 0.0

        grouped_scores: dict[str, list[float]] = {}
        for level, (_, score) in zip(levels, observations):
            grouped_scores.setdefault(level, []).append(score)
        for level, scores in grouped_scores.items():
            detail_rows.append(
                {
                    "config_field": field,
                    "grouping": grouping,
                    "level": level,
                    "n": len(scores),
                    "mean_psnr": statistics.mean(scores),
                    "std_psnr": standard_deviation(scores),
                    "median_psnr": statistics.median(scores),
                    "min_psnr": min(scores),
                    "max_psnr": max(scores),
                    "delta_from_overall_mean": statistics.mean(scores) - overall_mean,
                    "min_n_reliable": len(scores) >= min_group_size,
                }
            )
        association_rows.append(
            {
                "config_field": field,
                "association_type": association_type,
                "association": association,
                "abs_association": abs(association) if association is not None else None,
                "n_runs": len(observations),
                "n_levels": len(grouped_scores),
            }
        )

    detail_rows.sort(key=lambda item: (item["config_field"], -item["mean_psnr"]))
    association_rows.sort(key=lambda item: item["abs_association"] or 0.0, reverse=True)
    return detail_rows, association_rows


def group_identical_configs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(config_signature(row), []).append(row)

    def group_mean(members: list[dict[str, Any]]) -> float:
        scores = [numeric(row.get("metrics.psnr_mean")) for row in members]
        values = [score for score in scores if score is not None]
        return statistics.mean(values) if values else -math.inf

    output = []
    ordered_groups = sorted(groups.items(), key=lambda item: group_mean(item[1]), reverse=True)
    for index, (signature, members) in enumerate(ordered_groups, start=1):
        scores = [numeric(row.get("metrics.psnr_mean")) for row in members]
        scores = [float(score) for score in scores if score is not None]
        best_member = max(
            members,
            key=lambda row: numeric(row.get("metrics.psnr_mean"))
            if numeric(row.get("metrics.psnr_mean")) is not None else -math.inf,
        )
        output.append(
            {
                "config_group": f"G{index:03d}",
                "n_runs": len(members),
                "n_with_psnr": len(scores),
                "mean_psnr": statistics.mean(scores) if scores else None,
                "std_psnr": standard_deviation(scores) if scores else None,
                "best_psnr": max(scores) if scores else None,
                "best_run": best_member.get("run_id", best_member["run"]),
                "runs": ", ".join(row.get("run_id", row["run"]) for row in members),
                "configuration": json.dumps(dict(signature), ensure_ascii=False),
            }
        )
    return output


def comparable_config(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key.startswith("config.") and not is_metadata_config(key)
    }


def compare_to_best(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Record every run's PSNR and exact config changes against the best run."""
    valid = [row for row in rows if numeric(row.get("metrics.psnr_mean")) is not None]
    if not valid:
        return []
    best = max(valid, key=lambda row: float(numeric(row["metrics.psnr_mean"])))
    best_config = comparable_config(best)
    comparisons = []

    for row in valid:
        if row is best:
            continue
        other_config = comparable_config(row)
        differences = {
            key: {"best": best_config.get(key), "this_run": other_config.get(key)}
            for key in sorted(set(best_config) | set(other_config))
            if best_config.get(key) != other_config.get(key)
        }
        best_psnr = float(numeric(best["metrics.psnr_mean"]))
        run_psnr = float(numeric(row["metrics.psnr_mean"]))
        comparisons.append(
            {
                "best_run": best.get("run_id", best["run"]),
                "best_psnr": best_psnr,
                "comparison_run": row.get("run_id", row["run"]),
                "comparison_psnr": run_psnr,
                "psnr_delta_best_minus_run": best_psnr - run_psnr,
                "changed_field_count": len(differences),
                "changed_fields": ", ".join(differences),
                "config_differences": json.dumps(differences, ensure_ascii=False),
            }
        )

    # First show the closest config match; break ties with the higher PSNR run.
    comparisons.sort(
        key=lambda item: (item["changed_field_count"], -item["comparison_psnr"])
    )
    return comparisons


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_metric(value: Any) -> str:
    number = numeric(value)
    return f"{number:.4f}" if number is not None else "n/a"


def write_report(
    path: Path,
    ranked_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    association_rows: list[dict[str, Any]],
    factor_rows: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    min_group_size: int,
) -> None:
    valid = [row for row in ranked_rows if numeric(row.get("metrics.psnr_mean")) is not None]
    lines = [
        "# MCMC PSNR analysis",
        "",
        f"Runs with PSNR: **{len(valid)}** of {len(ranked_rows)}.",
        "",
        "Factor summaries are observational associations, not proof that a setting caused "
        "a PSNR change. They are most useful when the compared runs differ in only one "
        "setting and each level has enough runs.",
        "",
        f"Factor levels with fewer than {min_group_size} runs are marked unreliable.",
        "",
        "## Highest PSNR runs",
        "",
        "| Rank | Run | PSNR mean | SSIM mean | LPIPS mean | SAM (deg) mean |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(valid[:15], start=1):
        lines.append(
            f"| {rank} | {row.get('run_id', row['run'])} | {format_metric(row.get('metrics.psnr_mean'))} | "
            f"{format_metric(row.get('metrics.ssim_mean'))} | "
            f"{format_metric(row.get('metrics.lpips_mean'))} | "
            f"{format_metric(row.get('metrics.sam_deg_mean'))} |"
        )

    if valid:
        best = valid[0]
        lines.extend(
            [
                "",
                "## What changed in the best run?",
                "",
                f"Best run: **{best.get('run_id', best['run'])}**, PSNR **{format_metric(best.get('metrics.psnr_mean'))} dB**.",
                "",
            ]
        )
        nearest_same = next(
            (item for item in comparisons if item["changed_field_count"] == 0),
            None,
        )
        if nearest_same:
            lines.extend(
                [
                    f"Same-config repeat: **{nearest_same['comparison_run']}** scored "
                    f"{nearest_same['comparison_psnr']:.4f} dB "
                    f"(best is +{nearest_same['psnr_delta_best_minus_run']:.4f} dB). "
                    "This is a useful estimate of run-to-run variation with unchanged recorded settings.",
                    "",
                ]
            )
        nearest_different = next(
            (item for item in comparisons if item["changed_field_count"] > 0),
            None,
        )
        if nearest_different:
            lines.extend(
                [
                    f"Closest run with a different config: **{nearest_different['comparison_run']}** "
                    f"(PSNR {nearest_different['comparison_psnr']:.4f}; "
                    f"best is +{nearest_different['psnr_delta_best_minus_run']:.4f} dB).",
                    "",
                    "| Changed config field | Best run value | Comparison run value |",
                    "|---|---|---|",
                ]
            )
            differences = json.loads(nearest_different["config_differences"])
            for field, values in differences.items():
                lines.append(
                    f"| `{field}` | `{values['best']}` | `{values['this_run']}` |"
                )
        elif comparisons:
            nearest = comparisons[0]
            lines.extend(
                [
                    "Every other run has the same recorded config as the best run; "
                    "the nearest comparison is a repeated run with different PSNR.",
                    "",
                    f"Closest replicate: **{nearest['comparison_run']}**, PSNR "
                    f"{nearest['comparison_psnr']:.4f} dB "
                    f"(best is +{nearest['psnr_delta_best_minus_run']:.4f} dB).",
                ]
            )
        else:
            lines.append("No other runs with PSNR are available for a direct comparison.")

    lines.extend(["", "## Configuration fields most associated with PSNR", ""])
    if association_rows:
        lines.extend(
            ["| Config field | Statistic | Value | Runs | Levels |", "|---|---|---:|---:|---:|"]
        )
        for item in association_rows[:20]:
            value = item["association"]
            value_text = f"{value:.3f}" if value is not None else "n/a"
            lines.append(
                f"| `{item['config_field']}` | {item['association_type']} | {value_text} | "
                f"{item['n_runs']} | {item['n_levels']} |"
            )
    else:
        lines.append("No varying configuration fields had enough data to compare.")

    reliable = [row for row in factor_rows if row["min_n_reliable"]]
    reliable.sort(key=lambda row: row["delta_from_overall_mean"], reverse=True)
    lines.extend(["", "## Configuration levels with higher mean PSNR", ""])
    if reliable:
        lines.extend(
            ["| Config field | Level | Runs | Mean PSNR | Δ from overall |", "|---|---|---:|---:|---:|"]
        )
        for item in reliable[:20]:
            lines.append(
                f"| `{item['config_field']}` | `{item['level']}` | {item['n']} | "
                f"{item['mean_psnr']:.4f} | {item['delta_from_overall_mean']:+.4f} |"
            )
    else:
        lines.append("No factor level had enough runs for a stable group summary.")

    repeated = [group for group in group_rows if group["n_with_psnr"] > 1]
    lines.extend(["", "## Repeated configuration groups", ""])
    if repeated:
        lines.extend(
            ["| Group | Runs | Mean PSNR | Std PSNR | Best run |", "|---|---|---:|---:|---|"]
        )
        for group in repeated[:20]:
            lines.append(
                f"| {group['config_group']} | {group['runs']} | "
                f"{format_metric(group['mean_psnr'])} | {format_metric(group['std_psnr'])} | "
                f"{group['best_run']} |"
            )
    else:
        lines.append("No repeated full configurations were found after excluding paths, timestamps, and seeds.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root_path", nargs="?", type=Path,
        help="Results root, scene results folder, or one MCMC folder",
    )
    parser.add_argument(
        "--root", dest="root_option", type=Path, default=None,
        help="Results root, scene results folder, or one MCMC folder (legacy option)",
    )
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV output path (default: <root>/mcmc_results.csv)")
    parser.add_argument("--min-group-size", type=int, default=2,
                        help="Minimum runs for a factor level to be highlighted (default: 2)")
    parser.add_argument("--workers", type=int, default=8,
                        help="Concurrent run scans (default: 8)")
    parser.add_argument("--no-checkpoint-cache", action="store_true",
                        help="Recompute checkpoint summaries instead of using a local cache")
    parser.add_argument("--all-metrics-jsonl", action="store_true",
                        help="Export every metrics JSONL record as a standalone CSV, without loading checkpoints")
    parser.add_argument("--metrics-jsonl-output", type=Path, default=None,
                        help="JSONL metrics CSV path (default: <root>/mcmc_metrics_jsonl.csv); implies --all-metrics-jsonl")
    args = parser.parse_args()

    if args.min_group_size < 1:
        parser.error("--min-group-size must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    root = (args.root_option or args.root_path or DEFAULT_ROOT).expanduser().resolve()
    if args.all_metrics_jsonl or args.metrics_jsonl_output:
        jsonl_output = (
            args.metrics_jsonl_output.expanduser().resolve()
            if args.metrics_jsonl_output
            else root / "mcmc_metrics_jsonl.csv"
        )
        try:
            jsonl_output.parent.mkdir(parents=True, exist_ok=True)
            record_count = write_jsonl_metrics_csv(jsonl_output, root)
        except OSError as error:
            if args.metrics_jsonl_output:
                raise
            jsonl_output = fallback_output_path(root, jsonl_output.name)
            jsonl_output.parent.mkdir(parents=True, exist_ok=True)
            record_count = write_jsonl_metrics_csv(jsonl_output, root)
            print(f"Primary output save failed ({error}); used fallback {jsonl_output}")
        print(f"Wrote {record_count} JSONL metric records to {jsonl_output}")
        # This mode deliberately avoids loading checkpoints or producing
        # summary reports, which can be expensive for large experiment roots.
        return

    output = (
        args.output.expanduser().resolve()
        if args.output
        else root / "mcmc_results.csv"
    )
    cache_path = (
        output.with_name(f".{output.stem}_checkpoint_cache.json")
        if not args.no_checkpoint_cache
        else None
    )
    rows, discovered_count, skipped_incomplete = collect(
        root, workers=args.workers, cache_path=cache_path
    )
    if not rows:
        raise SystemExit(
            f"No runs with final checkpoints and final validation metrics found under {root} "
            f"({discovered_count} runs discovered, {skipped_incomplete} incomplete)."
        )

    # The main export is ranked best-first, with missing PSNR rows at the end.
    ranked_rows = sorted(
        rows,
        key=lambda row: numeric(row.get("metrics.psnr_mean"))
        if numeric(row.get("metrics.psnr_mean")) is not None else -math.inf,
        reverse=True,
    )
    for rank, row in enumerate(ranked_rows, start=1):
        row["psnr_rank"] = rank if numeric(row.get("metrics.psnr_mean")) is not None else ""

    print(f"Analyzing {len(ranked_rows)} completed runs...", file=sys.stderr, flush=True)
    factor_rows, association_rows = summarize_config_factors(
        ranked_rows, min_group_size=args.min_group_size
    )
    group_rows = group_identical_configs(ranked_rows)

    factor_output = output.with_name(f"{output.stem}_factor_analysis.csv")
    groups_output = output.with_name(f"{output.stem}_config_groups.csv")
    comparison_output = output.with_name(f"{output.stem}_best_run_comparison.csv")
    report_output = output.with_suffix(".md")
    comparisons = compare_to_best(ranked_rows)
    def save_outputs() -> None:
        print("Writing combined CSV files and report...", file=sys.stderr, flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output, ranked_rows)
        write_csv(factor_output, factor_rows)
        write_csv(groups_output, group_rows)
        write_csv(comparison_output, comparisons)
        write_report(
            report_output,
            ranked_rows,
            group_rows,
            association_rows,
            factor_rows,
            comparisons,
            args.min_group_size,
        )

    try:
        save_outputs()
    except OSError as error:
        if args.output:
            raise
        output = fallback_output_path(root, output.name)
        factor_output = output.with_name(f"{output.stem}_factor_analysis.csv")
        groups_output = output.with_name(f"{output.stem}_config_groups.csv")
        comparison_output = output.with_name(f"{output.stem}_best_run_comparison.csv")
        report_output = output.with_suffix(".md")
        save_outputs()

    top_five = [
        row for row in ranked_rows
        if numeric(row.get("metrics.psnr_mean")) is not None
    ][:5]
    for row in top_five:
        print(f"{row.get('run_id', row['run'])}: {float(numeric(row['metrics.psnr_mean'])):.4f} dB")
    print(
        f"Exported {len(ranked_rows)} completed runs from {discovered_count} discovered "
        f"({skipped_incomplete} incomplete runs skipped)."
    )
    print(f"Combined results: {output}")


if __name__ == "__main__":
    main()
