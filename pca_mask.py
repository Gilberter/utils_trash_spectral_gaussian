# rpca_single_image.py

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import (
    remove_small_holes,
    remove_small_objects,
)

# ============================================================
# RPCA / Principal Component Pursuit
# ============================================================


def rpca_background_separation(
    datacube,
    max_iter=100,
    tol=1e-5,
):
    """
    Separates a hyperspectral cube into:

        Low-rank background L
        Sparse foreground S

    Parameters
    ----------
    datacube : np.ndarray
        Hyperspectral cube with shape (H, W, B).

    max_iter : int
        Maximum number of RPCA iterations.

    tol : float
        Relative convergence tolerance.

    Returns
    -------
    foreground_cube : np.ndarray
        Sparse component S with shape (H, W, B).
    """

    H, W, B = datacube.shape

    # --------------------------------------------------------
    # H x W x B -> pixels x bands
    # --------------------------------------------------------

    X = datacube.reshape(
        H * W,
        B,
    ).astype(np.float64)

    # --------------------------------------------------------
    # RPCA initialization
    # --------------------------------------------------------

    L = np.zeros_like(X)
    S = np.zeros_like(X)
    Y = np.zeros_like(X)

    lam = 1.0 / np.sqrt(max(X.shape))

    mu = 10.0 * lam

    X_norm = np.linalg.norm(X, ord="fro")

    if X_norm == 0:
        return np.zeros_like(datacube)

    # --------------------------------------------------------
    # ALM optimization
    # --------------------------------------------------------

    for _ in range(max_iter):
        # ----------------------------------------------------
        # Low-rank update
        # ----------------------------------------------------

        A = X - S + (1.0 / mu) * Y

        U, sigma, Vt = np.linalg.svd(
            A,
            full_matrices=False,
        )

        sigma_thresholded = np.maximum(
            sigma - (1.0 / mu),
            0.0,
        )

        L_next = (U * sigma_thresholded) @ Vt

        # ----------------------------------------------------
        # Sparse update
        # ----------------------------------------------------

        residual = X - L_next + (1.0 / mu) * Y

        S_next = np.sign(residual) * np.maximum(
            np.abs(residual) - (lam / mu),
            0.0,
        )

        # ----------------------------------------------------
        # Constraint residual
        # ----------------------------------------------------

        Z = X - L_next - S_next

        Y += mu * Z

        relative_error = np.linalg.norm(Z, ord="fro") / X_norm

        L = L_next
        S = S_next

        if relative_error < tol:
            break

    # --------------------------------------------------------
    # Pixels x bands -> H x W x B
    # --------------------------------------------------------

    foreground_cube = S.reshape(
        H,
        W,
        B,
    )

    return foreground_cube


# ============================================================
# Foreground segmentation
# ============================================================


def segment_foreground(
    datacube,
    max_iter=100,
    tol=1e-5,
    min_size=50,
    hole_size=50,
):
    """
    Performs:

        HSI cube
             |
             v
        RPCA
             |
             v
        Sparse foreground
             |
             v
        Spectral energy
             |
             v
        Otsu threshold
             |
             v
        Morphological cleanup

    Returns
    -------
    binary_mask : np.ndarray
        Shape (H, W), boolean.

    foreground_cube : np.ndarray
        Shape (H, W, B).

    energy_map : np.ndarray
        Shape (H, W).

    threshold : float
        Otsu threshold.
    """

    # --------------------------------------------------------
    # RPCA
    # --------------------------------------------------------

    foreground_cube = rpca_background_separation(
        datacube,
        max_iter=max_iter,
        tol=tol,
    )

    # --------------------------------------------------------
    # Spectral energy
    # --------------------------------------------------------

    energy_map = np.linalg.norm(
        foreground_cube,
        axis=2,
    )

    # --------------------------------------------------------
    # Otsu threshold
    # --------------------------------------------------------

    if np.allclose(
        energy_map,
        energy_map.flat[0],
    ):
        threshold = energy_map.flat[0]

        binary_mask = energy_map > threshold

    else:
        threshold = threshold_otsu(energy_map)

        binary_mask = energy_map > threshold

    # --------------------------------------------------------
    # Morphological cleanup
    # --------------------------------------------------------

    binary_mask = remove_small_objects(
        binary_mask,
        min_size=min_size,
    )

    binary_mask = remove_small_holes(
        binary_mask,
        area_threshold=hole_size,
    )

    return (
        binary_mask,
        foreground_cube,
        energy_map,
        threshold,
    )


# ============================================================
# Visualization
# ============================================================


def normalize_for_display(image):
    """
    Robust percentile normalization for visualization.
    """

    image = np.asarray(
        image,
        dtype=np.float64,
    )

    finite = image[np.isfinite(image)]

    if finite.size == 0:
        return np.zeros_like(image)

    low = np.percentile(
        finite,
        1,
    )

    high = np.percentile(
        finite,
        99,
    )

    if high <= low:
        return np.zeros_like(image)

    image = (image - low) / (high - low)

    return np.clip(
        image,
        0.0,
        1.0,
    )


def create_rgb_preview(
    datacube,
    rgb_bands=None,
):
    """
    Creates a simple RGB visualization from
    three spectral bands.

    rgb_bands:
        [R, G, B]

    If None, automatically selects
    three approximately separated bands.
    """

    H, W, B = datacube.shape

    if rgb_bands is None:
        r = int(0.75 * (B - 1))
        g = int(0.50 * (B - 1))
        b = int(0.25 * (B - 1))

        rgb_bands = [r, g, b]

    r, g, b = rgb_bands

    rgb = np.stack(
        [
            datacube[..., r],
            datacube[..., g],
            datacube[..., b],
        ],
        axis=-1,
    )

    rgb = normalize_for_display(rgb)

    return rgb


def save_visualization(
    datacube,
    foreground_cube,
    energy_map,
    binary_mask,
    output_path,
    rgb_bands=None,
):
    """
    Saves one completely visual diagnostic figure.

    Panels:

        Original RGB
        RPCA foreground RGB
        Spectral energy
        Binary segmentation
        Overlay
    """

    # --------------------------------------------------------
    # RGB original
    # --------------------------------------------------------

    rgb_original = create_rgb_preview(
        datacube,
        rgb_bands=rgb_bands,
    )

    # --------------------------------------------------------
    # RGB foreground
    # --------------------------------------------------------

    rgb_foreground = create_rgb_preview(
        foreground_cube,
        rgb_bands=rgb_bands,
    )

    # --------------------------------------------------------
    # Normalize energy
    # --------------------------------------------------------

    energy_display = normalize_for_display(energy_map)

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = rgb_original.copy()

    overlay[binary_mask] = 0.35 * overlay[binary_mask] + 0.65 * np.array(
        [1.0, 0.0, 0.0]
    )

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
    )

    ax = axes.ravel()

    # Original
    ax[0].imshow(rgb_original)

    ax[0].set_title("Input")

    ax[0].axis("off")

    # Foreground
    ax[1].imshow(rgb_foreground)

    ax[1].set_title("RPCA Foreground")

    ax[1].axis("off")

    # Energy
    im = ax[2].imshow(
        energy_display,
        cmap="viridis",
    )

    ax[2].set_title("Spectral Energy")

    ax[2].axis("off")

    fig.colorbar(
        im,
        ax=ax[2],
        fraction=0.046,
        pad=0.04,
    )

    # Binary mask
    ax[3].imshow(
        binary_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    ax[3].set_title("Foreground Mask")

    ax[3].axis("off")

    # Overlay
    ax[4].imshow(overlay)

    ax[4].set_title("Foreground Overlay")

    ax[4].axis("off")

    # Masked energy
    masked_energy = energy_display.copy()

    masked_energy[~binary_mask] = 0.0

    ax[5].imshow(
        masked_energy,
        cmap="viridis",
    )

    ax[5].set_title("Foreground Energy")

    ax[5].axis("off")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Save results
# ============================================================


def save_results(
    output_dir,
    foreground_cube,
    binary_mask,
    energy_map,
    threshold,
):
    """
    Saves numerical outputs.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        output_dir / "foreground_cube.npy",
        foreground_cube.astype(np.float32),
    )

    np.save(
        output_dir / "foreground_mask.npy",
        binary_mask.astype(np.uint8),
    )

    np.save(
        output_dir / "energy_map.npy",
        energy_map.astype(np.float32),
    )

    np.save(
        output_dir / "otsu_threshold.npy",
        np.asarray(
            threshold,
            dtype=np.float32,
        ),
    )


# ============================================================
# Main
# ============================================================


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to one hyperspectral .npy cube",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for output results",
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--tol",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--min-size",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--hole-size",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--rgb-bands",
        type=int,
        nargs=3,
        default=None,
        metavar=("R", "G", "B"),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load ONE hyperspectral image
    # --------------------------------------------------------

    datacube = np.load(args.input)

    if datacube.ndim != 3:
        raise ValueError("Input cube must have shape (H, W, B).")

    # --------------------------------------------------------
    # Segmentation
    # --------------------------------------------------------

    (
        binary_mask,
        foreground_cube,
        energy_map,
        threshold,
    ) = segment_foreground(
        datacube,
        max_iter=args.max_iter,
        tol=args.tol,
        min_size=args.min_size,
        hole_size=args.hole_size,
    )

    # --------------------------------------------------------
    # Save numerical results
    # --------------------------------------------------------

    save_results(
        args.output_dir,
        foreground_cube,
        binary_mask,
        energy_map,
        threshold,
    )

    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    output_path = Path(args.output_dir) / "rpca_foreground_visualization.png"

    save_visualization(
        datacube=datacube,
        foreground_cube=foreground_cube,
        energy_map=energy_map,
        binary_mask=binary_mask,
        output_path=output_path,
        rgb_bands=args.rgb_bands,
    )


if __name__ == "__main__":
    main()
