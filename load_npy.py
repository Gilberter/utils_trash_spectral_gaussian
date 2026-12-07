import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from utils_color import spectrum_to_rgb  # Ensure this is accessible

# pixel_groups = {
#     "window_edge": [(175, 68), (172, 222), (220, 149)],
#     "window": [(184, 153), (163, 206), (183, 88)],
#     "kettle_1": [(307, 73), (316, 60), (293, 83)],
#     "kettle_2": [(305, 161), (295, 147), (307, 178)],
#     "kettle_3": [(303, 241), (289, 230), (308, 226)],
#     "door": [(177, 342), (307, 327), (304, 390)],
#     "pot": [(367, 367), (358, 379), (356, 345)],
# }


def calculate_sam(spectrum_a, spectrum_b):
    """Calculates the Spectral Angle Mapper (SAM) between two spectra in radians."""
    dot_product = np.dot(spectrum_a, spectrum_b)
    norm_a = np.linalg.norm(spectrum_a)
    norm_b = np.linalg.norm(spectrum_b)

    # Clip to [-1.0, 1.0] to prevent valid domain errors in arccos due to float precision
    cos_theta = np.clip(dot_product / (norm_a * norm_b), -1.0, 1.0)
    return np.arccos(cos_theta)


# 1. File paths and parameters
npy_file = (
    "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/ajar/ajar_npy_11/train/r_1.npy"
)
output_dir = "test/ajar/spectral_signatures/train_11"

start_wavelength = 450
end_wavelength = 650
num_bands = 21
wavelengths = np.linspace(start_wavelength, end_wavelength, num_bands)


# 2. Define the pixel coordinates STRICTLY as (Row, Column) -> (Y, X)
pixel_groups = {
    "window_edge": [(175, 68), (172, 222), (220, 149)],
    "window": [(184, 153), (163, 206), (183, 88)],
    "kettle_1": [(307, 73), (316, 60), (293, 83)],
    "kettle_2": [(305, 161), (295, 147), (307, 178)],
    "kettle_3": [(303, 241), (289, 230), (308, 226)],
    "door": [(177, 342), (307, 327), (304, 390)],
    "pot": [(367, 367), (358, 379), (356, 345)],
    "wall": [(184, 260), (193, 433), (176, 30)],
    "floot": [(420, 86), (430, 230), (450, 420)],
}

# 3. Load Data & Convert to RGB for Context Patches
print(f"Loading HSI data from: {npy_file}")
hsi_data = np.load(npy_file)
os.makedirs(output_dir, exist_ok=True)

print("Converting cube to RGB for patch extraction...")
full_rgb = spectrum_to_rgb(hsi_data)

patch_half_size = 15  # Creates a 31x31 pixel patch (15 pixels in each direction)
max_row, max_col, _ = hsi_data.shape

print("\n--- Processing Groups and Calculating SAM ---")

# 4. Extract, calculate SAM, plot, and save per group
for object_name, pixels in pixel_groups.items():
    num_pixels = len(pixels)

    # --- PRE-CALCULATE INTRA-GROUP SAM ---
    spectra = []
    valid_coords = []
    pixel_labels = [f"P{i + 1}" for i in range(num_pixels)]

    # Safely extract spectra using array[row, column]
    for row, col in pixels:
        try:
            spectra.append(hsi_data[row, col, :])
            valid_coords.append((row, col))
        except IndexError:
            print(
                f"Warning: SAM calculation skipping out-of-bounds pixel ({row}, {col})"
            )

    # Calculate all pairwise SAMs and format them for the plot title
    sam_title_strings = []
    print(f"\nGroup: {object_name.replace('_', ' ').title()}")
    for (i, s1), (j, s2) in itertools.combinations(enumerate(spectra), 2):
        sam_val = calculate_sam(s1, s2)
        coord1, coord2 = valid_coords[i], valid_coords[j]
        print(
            f"  SAM [R:{coord1[0]}, C:{coord1[1]}] vs [R:{coord2[0]}, C:{coord2[1]}] -> {sam_val:.4f} rad"
        )

        # Format string for the plot title: e.g., "P1-P2: 0.0432"
        sam_title_strings.append(f"{pixel_labels[i]}-{pixel_labels[j]}: {sam_val:.4f}")

    # Group the pairwise strings so the title doesn't run off the edge of the screen
    # e.g., joins 3 pairs per line
    sam_title_formatted = "\n".join(
        [
            " | ".join(sam_title_strings[i : i + 3])
            for i in range(0, len(sam_title_strings), 3)
        ]
    )

    # --- PLOTTING ---
    fig = plt.figure(
        figsize=(6 + 3 * num_pixels, 5.5)
    )  # Made slightly taller to fit the pairwise title

    # Main Subplot: Overlapping Spectral Signatures
    ax_plot = plt.subplot(1, num_pixels + 1, 1)

    # Embed the specific SAM combinations directly into the visual output
    ax_plot.set_title(
        f"{object_name.replace('_', ' ').title()}\nPairwise SAM (rad):\n{sam_title_formatted}",
        fontweight="bold",
        fontsize=10,
    )
    ax_plot.set_xlabel("Wavelength (nm)")
    ax_plot.set_ylabel("Reflectance")
    ax_plot.grid(True, linestyle=":", alpha=0.7)

    colors = ["crimson", "dodgerblue", "forestgreen", "darkorange", "purple"]

    for idx, (row, col) in enumerate(pixels):
        color = colors[idx % len(colors)]
        p_label = pixel_labels[idx]

        try:
            # array[row, col, band]
            pixel_spectrum = hsi_data[row, col, :]
            ax_plot.plot(
                wavelengths,
                pixel_spectrum,
                color=color,
                lw=2,
                label=f"{p_label} (R:{row}, C:{col})",
            )

            row_start = max(0, row - patch_half_size)
            row_end = min(max_row, row + patch_half_size + 1)
            col_start = max(0, col - patch_half_size)
            col_end = min(max_col, col + patch_half_size + 1)

            patch = full_rgb[row_start:row_end, col_start:col_end]

            ax_patch = plt.subplot(1, num_pixels + 1, idx + 2)

            if patch.max() > 1.0:
                patch = patch / 255.0

            ax_patch.imshow(patch)
            ax_patch.set_title(f"{p_label}: ({row}, {col})")
            ax_patch.axis("off")

            center_x = col - col_start
            center_y = row - row_start
            ax_patch.scatter(
                center_x, center_y, color=color, marker="x", s=120, linewidth=2.5
            )

            rect = patches.Rectangle(
                (0, 0),
                patch.shape[1] - 1,
                patch.shape[0] - 1,
                linewidth=4,
                edgecolor=color,
                facecolor="none",
            )
            ax_patch.add_patch(rect)

        except IndexError:
            print(f"Error plotting: Pixel ({row}, {col}) is out of bounds.")

    ax_plot.legend()
    plt.tight_layout()

    filename = f"comparison_{object_name}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  └─ Saved figure: {filepath}")

print("\n✅ All group extractions and patch comparisons complete.")
