#!/usr/bin/env python3
"""Find COLMAP sparse/0 models and write a plain-text inventory.

By default scans the COLMAP outputs directory containing this script. A model
directory is recognized by its cameras, images, and points3D binary or text
files; the directory does not have to be literally named ``0``.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


REQUIRED_GROUPS = (
    ("cameras.bin", "cameras.txt"),
    ("images.bin", "images.txt"),
    ("points3D.bin", "points3D.txt"),
)


def inspect(root: Path):
    models = []
    incomplete = []
    for directory in sorted(p for p in root.rglob("*") if p.is_dir()):
        present = [any((directory / name).is_file() for name in group) for group in REQUIRED_GROUPS]
        if all(present):
            models.append(directory)
        elif any(present):
            missing = [
                "/".join(group)
                for group, found in zip(REQUIRED_GROUPS, present)
                if not found
            ]
            incomplete.append((directory, missing))
    return models, incomplete


def main():
    default_root = Path(__file__).resolve().parent / "outputs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=default_root,
                        help=f"directory to scan (default: {default_root})")
    parser.add_argument("--output", type=Path, default=None,
                        help="inventory text file (default: ROOT/sparse0_inventory.txt)")
    parser.add_argument("--colmap", default="colmap",
                        help="COLMAP executable (default: colmap on PATH)")
    parser.add_argument("--list-only", action="store_true",
                        help="list model directories without converting binary models")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"scan root is not a directory: {root}")
    output = args.output.expanduser().resolve() if args.output else root / "sparse0_inventory.txt"
    models, incomplete = inspect(root)

    converted = []
    if not args.list_only:
        for model in models:
            if not all((model / f"{stem}.bin").is_file()
                       for stem in ("cameras", "images", "points3D")):
                continue
            with tempfile.TemporaryDirectory(prefix="colmap_model_txt_") as tmp:
                subprocess.run(
                    [args.colmap, "model_converter", "--input_path", str(model),
                     "--output_path", tmp, "--output_type", "TXT"],
                    check=True,
                )
                for name in ("cameras.txt", "images.txt", "points3D.txt"):
                    source = Path(tmp) / name
                    if not source.is_file():
                        raise RuntimeError(f"COLMAP did not create expected file: {source}")
                    shutil.copy2(source, model / name)
                    converted.append(model / name)

    lines = ["COLMAP sparse model inventory", f"Scan root: {root}", ""]
    if models:
        lines.append(f"Complete models found: {len(models)}")
        lines.extend(str(model) for model in models)
        if converted:
            lines.extend(["", f"Converted binary files to TXT: {len(converted)}"])
            lines.extend(str(path) for path in converted)
    else:
        lines.append("Complete models found: 0")
    if incomplete:
        lines.extend(["", f"Incomplete COLMAP-like directories: {len(incomplete)}"])
        for directory, missing in incomplete:
            lines.append(f"{directory} (missing one of: {'; '.join(missing)})")
    lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Found {len(models)} complete model(s); converted {len(converted)} file(s); inventory: {output}")


if __name__ == "__main__":
    main()
