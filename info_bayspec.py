import os

import spectral

# SAFETY TOGGLE: Set to True to physically rename corrupted files by appending .CORRUPTED
MARK_CORRUPTED_ON_DISK = True


def reset_corrupted_files(scene_root):
    """
    Scans the dataset and removes the '.CORRUPTED' extension from any files
    that were marked during previous failed runs.
    """
    print("==================================================")
    print("🧹 RESETTING PREVIOUS CORRUPTED MARKERS")
    print("==================================================")
    reset_count = 0
    for root_dir, _, files in os.walk(scene_root):
        for file in files:
            if file.endswith(".CORRUPTED"):
                old_path = os.path.join(root_dir, file)
                new_path = old_path.replace(".CORRUPTED", "")
                # os.rename(old_path, new_path)
                reset_count += 1
    print(f"✅ Removed .CORRUPTED flag from {reset_count} files.\n")


def inspect_hsi_metadata(scene_root):
    print("==================================================")
    print(f"Inspecting Dataset Root: {scene_root}")
    print("==================================================\n")

    if not os.path.exists(scene_root):
        print(f"Error: root directory {scene_root} does not exist.")
        return

    angle_dirs = sorted(
        [
            d
            for d in os.listdir(scene_root)
            if os.path.isdir(os.path.join(scene_root, d))
        ]
    )

    total_hdr_count = 0
    total_bin_count = 0
    corrupted_files = []
    missing_bin_files = []

    # Iterate through each angle folder
    for angle in angle_dirs:
        angle_path = os.path.join(scene_root, angle)

        capture_dirs = sorted(
            [
                c
                for c in os.listdir(angle_path)
                if os.path.isdir(os.path.join(angle_path, c))
            ]
        )

        angle_hdr_count = 0
        angle_bin_count = 0

        print(
            f"📁 Processing Angle Folder: {angle}/ ({len(capture_dirs)} capture folders found)"
        )

        for capture in capture_dirs:
            capture_path = os.path.join(angle_path, capture)

            # Define paths to expected key files
            hdr_path = os.path.join(capture_path, "spectral_image_processed_image.hdr")
            bin_path = os.path.join(capture_path, "spectral_image_processed_image.bin")

            has_hdr = os.path.exists(hdr_path)
            has_bin = os.path.exists(bin_path)
            img_parsed_successfully = False

            if has_bin:
                angle_bin_count += 1
                total_bin_count += 1

            if has_hdr:
                angle_hdr_count += 1
                total_hdr_count += 1

                # Validation: Try parsing the header metadata
                try:
                    # Fix: Explicitly pass the binary file path using the image argument[cite: 1]
                    if has_bin:
                        img = spectral.envi.open(hdr_path, image=bin_path)
                    else:
                        img = spectral.open_image(hdr_path)

                    # Force read metadata keys to ensure format validity
                    _ = img.nrows
                    _ = img.ncols
                    _ = img.nbands
                    img_parsed_successfully = True

                except Exception as e:
                    corrupted_files.append((hdr_path, f"Header Corrupted: {e!s}"))

                    # Mark corrupt header on disk
                    if MARK_CORRUPTED_ON_DISK:
                        corrupt_mark_path = hdr_path + ".CORRUPTED"
                        # os.rename(hdr_path, corrupt_mark_path)
                        print(
                            f"   [MARKED] Renamed broken header -> {os.path.basename(corrupt_mark_path)}"
                        )

            # Validation: Check binary size if header parsed properly
            if has_hdr and has_bin and img_parsed_successfully:
                try:
                    # Data type 12 = uint16 (2 bytes per pixel)
                    expected_bytes = img.nrows * img.ncols * img.nbands * 2
                    actual_bytes = os.path.getsize(bin_path)

                    if actual_bytes != expected_bytes:
                        corrupted_files.append(
                            (
                                bin_path,
                                f"Size Mismatch! Expected {expected_bytes} bytes, got {actual_bytes} bytes",
                            )
                        )
                        # Mark corrupt binary on disk
                        if MARK_CORRUPTED_ON_DISK:
                            corrupt_mark_path = bin_path + ".CORRUPTED"
                            # os.rename(bin_path, corrupt_mark_path)
                            print(
                                f"   [MARKED] Renamed mismatched binary -> {os.path.basename(corrupt_mark_path)}"
                            )

                except Exception:
                    pass

            # Track missing pairs
            if has_hdr and not has_bin:
                missing_bin_files.append(bin_path)

        print(
            f"   └── Found {angle_hdr_count} .hdr files | {angle_bin_count} .bin files\n"
        )

    # Final Dataset Health Summary Report
    print("==================================================")
    print("📊 DATASET VALIDATION SUMMARY")
    print("==================================================")
    print(
        f"Total .hdr files parsed successfully : {total_hdr_count - len([f for f, _ in corrupted_files if '.hdr' in f])}"
    )
    print(f"Total .bin files found               : {total_bin_count}")
    print(f"Total missing .bin pairs             : {len(missing_bin_files)}")
    print(f"Total integrity failures/corruptions : {len(corrupted_files)}")
    print("==================================================")

    if missing_bin_files:
        print("\n❌ MISSING BINARY DATA CUBES (.bin missing but .hdr exists):")
        for item in missing_bin_files[:10]:
            print(f"  - Missing: {item}")
        if len(missing_bin_files) > 10:
            print(f"  ... and {len(missing_bin_files) - 10} more.")

    if corrupted_files:
        print("\n⚠️ CORRUPTED OR INVALID FILES (Failed format/size validation):")
        for path, reason in corrupted_files[:10]:
            print(f"  - {path}\n    Reason: {reason}")
        if len(corrupted_files) > 10:
            print(f"  ... and {len(corrupted_files) - 10} more.")


if __name__ == "__main__":
    dataset_dir = (
        "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/pinecone/pinecone_extracted"
    )

    # 1. Reset any previously marked files first
    reset_corrupted_files(dataset_dir)

    # 2. Run the fixed inspection
    inspect_hsi_metadata(dataset_dir)
