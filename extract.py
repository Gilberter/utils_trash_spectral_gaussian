import os
import zipfile
import shutil
import tempfile
from pathlib import Path

def collect_and_zip(root_dir: str, output_zip: str = "collected_exr.zip"):
    """
    Collect r_0.exr from each wavelength/val/ folder in root_dir and zip them.
    
    Args:
        root_dir: Path to the main folder containing wavelength subfolders (e.g., 450..650)
        output_zip: Name of the output ZIP file
    """
    root = Path(root_dir).resolve()
    if not root.exists():
        print(f"❌ Root directory not found: {root}")
        return

    # Temporary directory to stage files
    with tempfile.TemporaryDirectory(prefix="exr_collect_") as tmpdir:
        tmp_path = Path(tmpdir)
        found = 0

        # Iterate over all immediate subdirectories
        for subdir in root.iterdir():
            if not subdir.is_dir():
                continue

            # Try to parse the folder name as an integer (wavelength)
            try:
                wl = int(subdir.name)
            except ValueError:
                continue

            # Only consider wavelengths between 450 and 650 (inclusive)
            if not (450 <= wl <= 650):
                continue

            # Construct expected file path: subdir/val/r_0.exr
            exr_file = subdir / "val" / "r_8.exr"
            if not exr_file.is_file():
                print(f"⚠️  Skipping {wl} nm: r_8.exr not found in {exr_file.parent}")
                continue

            # Copy file to temp dir with a unique name
            new_name = f"r_8_{wl:03d}.exr"   # e.g., r_0_450.exr
            dest_file = tmp_path / new_name
            shutil.copy2(exr_file, dest_file)
            print(f"✅ Collected {wl} nm -> {new_name}")
            found += 1

        if found == 0:
            print("❌ No files collected. Nothing to zip.")
            return

        # Create ZIP archive
        print(f"\n📦 Creating ZIP archive: {output_zip}")
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for file_path in tmp_path.glob("*.exr"):
                zf.write(file_path, arcname=file_path.name)

        print(f"✅ ZIP created: {output_zip} (contains {found} files)")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Collect r_0.exr from wavelength/val/ folders and zip them.")
    parser.add_argument("--root_dir", required=True, help="Root directory containing wavelength subfolders (450..650)")
    parser.add_argument("--output_zip", default="collected_exr.zip", help="Output ZIP file name")
    args = parser.parse_args()

    collect_and_zip(args.root_dir, args.output_zip)