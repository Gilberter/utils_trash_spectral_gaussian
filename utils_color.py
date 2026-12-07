import argparse
import glob
import os

import cv2
import numpy as np


# XYZ from chromaticity helper
def xyz_from_xy(x, y):
    return np.array((x, y, 1 - x - y))


ILUMINANT = {
    "D65": xyz_from_xy(0.3127, 0.3291),
    "E": xyz_from_xy(1 / 3, 1 / 3),
}

COLOR_SPACE = {
    "sRGB": (
        xyz_from_xy(0.64, 0.33),
        xyz_from_xy(0.30, 0.60),
        xyz_from_xy(0.15, 0.06),
        ILUMINANT["D65"],
    ),
    "AdobeRGB": (
        xyz_from_xy(0.64, 0.33),
        xyz_from_xy(0.21, 0.71),
        xyz_from_xy(0.15, 0.06),
        ILUMINANT["D65"],
    ),
    "AppleRGB": (
        xyz_from_xy(0.625, 0.34),
        xyz_from_xy(0.28, 0.595),
        xyz_from_xy(0.155, 0.07),
        ILUMINANT["D65"],
    ),
    "UHDTV": (
        xyz_from_xy(0.708, 0.292),
        xyz_from_xy(0.170, 0.797),
        xyz_from_xy(0.131, 0.046),
        ILUMINANT["D65"],
    ),
    "CIERGB": (
        xyz_from_xy(0.7347, 0.2653),
        xyz_from_xy(0.2738, 0.7174),
        xyz_from_xy(0.1666, 0.0089),
        ILUMINANT["E"],
    ),
}


# CIE Analytical CMF (Color Matching Function)


def piecewise_gaussian(x, mu, tau1, tau2):
    result = np.zeros_like(x, dtype=np.float64)
    left_mask = x < mu
    right_mask = x >= mu
    result[left_mask] = np.exp((-0.5 * tau1**2) * ((x[left_mask] - mu) ** 2))
    result[right_mask] = np.exp((-0.5 * tau2**2) * ((x[right_mask] - mu) ** 2))
    return result


def x_bar_1931(wavelength):
    return (
        1.056 * piecewise_gaussian(wavelength, 599.8, 0.0264, 0.0323)
        + 0.362 * piecewise_gaussian(wavelength, 442.0, 0.0624, 0.0374)
        - 0.065 * piecewise_gaussian(wavelength, 501.1, 0.0490, 0.0382)
    )


def y_bar_1931(wavelength):
    return 0.821 * piecewise_gaussian(
        wavelength, 568.8, 0.0213, 0.0247
    ) + 0.286 * piecewise_gaussian(wavelength, 530.9, 0.0613, 0.0322)


def z_bar_1931(wavelength):
    return 1.217 * piecewise_gaussian(
        wavelength, 437.0, 0.0845, 0.0278
    ) + 0.681 * piecewise_gaussian(wavelength, 459.0, 0.0385, 0.0725)


def compute_cmf_1931(wavelength):
    x_bar = x_bar_1931(wavelength)  # shape (N,)
    y_bar = y_bar_1931(wavelength)
    z_bar = z_bar_1931(wavelength)
    return np.stack(
        [x_bar, y_bar, z_bar], axis=1
    )  # shape (N,3) where N is the number of wavelengths (bands)


class ColourSystem:
    def __init__(self, start=450, end=650, bands=21, cspace="sRGB", white_rgb=False):

        wavelength = np.linspace(start, end, bands)

        self.cmf = compute_cmf_1931(wavelength)
        self.white_rgb = white_rgb

        self.red, self.green, self.blue, self.white = COLOR_SPACE[cspace]

        # The chromaticity matrix (rgb -> xyz) and its inverse
        self.M = np.vstack((self.red, self.green, self.blue)).T
        self.MI = np.linalg.inv(self.M)

        # White scaling array
        self.wscale = self.MI.dot(self.white)

        # xyz -> rgb transformation matrix
        self.A = self.MI / self.wscale[:, np.newaxis]

        # Cache the transform matrix
        self._transform = self._compute_transform()

    # def _compute_transform(self):
    #     """spectrum (N, bands) -> rgb (N, 3), no cross-band normalization."""
    #     XYZ = self.cmf  # (bands, 3)
    #     RGB = XYZ @ self.A.T  # (bands, 3)
    #     # Normalize so white spectrum maps to (1,1,1)
    #     white_rgb = np.ones((1, XYZ.shape[0])) @ RGB  # sum over bands
    #     RGB = RGB / white_rgb  # scale each channel
    #     return RGB  # (bands, 3)

    def _compute_transform(self):
        """spectrum (N, bands) -> rgb (N, 3) preserving illuminant chromaticity. The Spectral Cubes are in Radiance Units"""
        XYZ = self.cmf  # shape (bands, 3)
        RGB = XYZ @ self.A.T  # shape (bands, 3)

        # Single scalar normalization preserves the D65 white point in self.A
        if self.white_rgb:
            divide = np.sum(RGB, axis=0, keepdims=True)

        else:
            divide = np.sum(XYZ[:, 1])

        return RGB / divide

    def spec_to_rgb(self, spec):
        """Convert a spectrum to an rgb value."""
        return spec @ self._transform  # (N, 3)


# Module-level cache
_colour_system_cache = {}


def spectrum_to_rgb(
    spectrum,
    start=450,
    end=650,
    bands=21,
    exposure=None,
    apply_gamma=False,
    white_rgb=False,
    wb_gains=None,
    black_level=None,
):
    """
    Convert a numpy spectrum array to an RGB image.

    Parameters:
    -----------
    spectrum : np.ndarray
        Input array. Can be shaped (bands, H, W) like your files, or (H, W, bands).
    """
    # 1. Automatically handle shape formatting
    # If shape is (21, 512, 512), move bands to the back -> (512, 512, 21)
    if spectrum.shape[0] == bands and len(spectrum.shape) == 3:
        spectrum = np.moveaxis(spectrum, 0, -1)

    assert spectrum.shape[-1] == bands, (
        f"Expected {bands} bands at the last dimension, got {spectrum.shape[-1]}"
    )

    # 2. Flatten spatial dimensions for matrix multiplication
    original_shape = spectrum.shape
    spec_2d = spectrum.reshape(-1, bands)

    cs = get_colour_system(
        start=start,
        end=end,
        bands=bands,
        white_rgb=white_rgb,
    )
    rgb_2d = np.maximum(cs.spec_to_rgb(spec_2d), 0.0)
    if black_level is not None:
        rgb_2d = np.maximum(rgb_2d - black_level, 0.0)
    if wb_gains is not None:
        rgb_2d = rgb_2d * wb_gains

    # Calculate ideal exposure automatically if not explicitly provided
    if exposure is None:
        exposure = compute_ideal_exposure(rgb_2d)

    rgb_2d = np.clip(rgb_2d * exposure, 0.0, 1.0)

    # 5. Apply standard sRGB Gamma correction curve
    if apply_gamma:
        rgb_2d = np.where(
            rgb_2d < 0.0031308, 12.92 * rgb_2d, 1.055 * (rgb_2d ** (1.0 / 2.4)) - 0.055
        )

    # 6. Reshape back to spatial dimensions (H, W, 3)
    rgb = rgb_2d.reshape(original_shape[:-1] + (3,))
    return rgb


def compute_ideal_exposure(
    rgb_linear,
    key_value=0.18,
    highlight_percentile=99.5,
    max_highlight=1.1,
    min_luma=1e-6,
):
    """
    Calculate a single scalar exposure multiplier for linear RGB radiance.

    Parameters:
    -----------
    rgb_linear : np.ndarray
        2D array of shape (N_pixels, 3) with non-negative linear RGB values.
    key_value : float
        Target linear luminance for midtones (0.18 = standard 18% photographic gray).
    highlight_percentile : float
        Upper percentile checked against `max_highlight` to prevent blown-out skies/speculars.
    max_highlight : float
        Maximum allowed linear value at `highlight_percentile` (1.0 = zero clipping;
        1.1–1.2 allows slight specular clipping for punchier contrast).
    min_luma : float
        Threshold below which pixels are treated as empty/masked black background.
    """
    # NumPy row/column reminder:
    # `rgb_linear` is a 2D table of shape (N_pixels, 3):
    #   axis=0 (rows)    -> individual pixels
    #   axis=1 (columns) -> color channels [0=R, 1=G, 2=B]
    # Slicing `[:, 0]` selects all rows down column 0 (Red).
    luma = (
        0.2126 * rgb_linear[:, 0]
        + 0.7152 * rgb_linear[:, 1]
        + 0.0722 * rgb_linear[:, 2]
    )

    # Ignore pure-black masked/void background pixels so they don't bias the average
    valid_luma = luma[luma > min_luma]
    if valid_luma.size == 0:
        return 1.0

    # 1. Geometric mean (log-average luminance) maps scene midtones to 18% gray
    log_avg_luma = np.exp(np.mean(np.log(valid_luma + 1e-8)))
    exposure = key_value / max(log_avg_luma, 1e-8)

    # 2. Highlight guard: cap exposure if bright outdoor skies or speculars clip too hard
    p_high = np.percentile(valid_luma, highlight_percentile)
    if p_high > 1e-8 and (p_high * exposure) > max_highlight:
        exposure = max_highlight / p_high

    return float(exposure)


def get_colour_system(start=450, end=650, bands=21, cspace="sRGB", white_rgb=False):

    key = (start, end, bands, cspace, white_rgb)
    if key not in _colour_system_cache:
        _colour_system_cache[key] = ColourSystem(
            start=start,
            end=end,
            bands=bands,
            cspace=cspace,
            white_rgb=white_rgb,
        )
    return _colour_system_cache[key]


def compute_scene_balance(
    npy_files,
    start=450,
    end=650,
    bands=21,
    cspace="sRGB",
    sample_stride=16,
    white_rgb=False,
    awb=False,
):
    """Compute consistent black level, white-balance gains, and exposure across all views."""
    cs = get_colour_system(
        start=start,
        end=end,
        bands=bands,
        cspace=cspace,
        white_rgb=white_rgb,
    )

    sampled_rgb = []
    for path in npy_files:
        cube = np.load(path, mmap_mode="r")
        if cube.ndim == 3 and cube.shape[0] == bands and cube.shape[-1] != bands:
            cube = np.moveaxis(cube, 0, -1)
        sub_2d = cube[::sample_stride, ::sample_stride, :].reshape(-1, bands)
        sampled_rgb.append(np.maximum(cs.spec_to_rgb(sub_2d), 0.0))

    # Stack sampled pixels vertically along axis=0:
    #   axis=0 (rows)    -> pixels
    #   axis=1 (columns) -> [0=R, 1=G, 2=B]
    all_pixels = np.concatenate(sampled_rgb, axis=0)

    black_level = np.zeros(3, dtype=np.float64)
    wb_gains = np.ones(3, dtype=np.float64)

    if awb:
        # Remove sensor dark-current offset down each column (axis=0) before boosting blue
        black_level = np.percentile(all_pixels, 0.5, axis=0)
        all_pixels = np.maximum(all_pixels - black_level, 0.0)

        luma = (
            0.2126 * all_pixels[:, 0]
            + 0.7152 * all_pixels[:, 1]
            + 0.0722 * all_pixels[:, 2]
        )
        valid = all_pixels[luma > 1e-6]
        if valid.size > 0:
            # 95th percentile down rows (axis=0) per RGB column
            white_ref = np.percentile(valid, 95, axis=0)
            if np.all(white_ref > 1e-8):
                wb_gains = np.clip(white_ref[1] / white_ref, 0.35, 8.0)
                all_pixels = all_pixels * wb_gains

    exposure = compute_ideal_exposure(all_pixels)
    return exposure, wb_gains, black_level


def main():
    parser = argparse.ArgumentParser(
        description="Convert Hyperspectral .npy cubes to standard RGB images."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing the input .npy files.",
    )

    parser.add_argument("--check-shape", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the output .png images.",
    )
    parser.add_argument("--gamma", action="store_true")
    parser.add_argument(
        "--start", type=float, required=True, help="Starting wavelength (nm)."
    )
    parser.add_argument(
        "--end", type=float, required=True, help="Ending wavelength (nm)."
    )
    parser.add_argument(
        "--bands", type=int, required=True, help="Number of spectral bands."
    )
    parser.add_argument("--white-rgb", action="store_true")
    parser.add_argument("--awb", action="store_true")

    args = parser.parse_args()

    # splits = ["train", "val"]
    # Grab all .npy files in the input directory

    # for split in splits:
    npy_files = sorted(glob.glob(os.path.join(args.input_dir, "*.npy")))

    if not npy_files:
        print(f"❌ No .npy files found in: {args.input_dir}")
        return

    if args.check_shape:
        first_file = np.load(npy_files[0])
        last_file = np.load(npy_files[-1])
        print(
            f"Check Shape First Spectral Cube {first_file.shape} Min: {first_file.min():.3f} Max {first_file.max():.3f} \n and Last {last_file.shape} Min {last_file.min():.3f} Max {last_file.max():.3f}"
        )
        return
    print(f"\n🚀 Found {len(npy_files)} files. Starting RGB conversion...")

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    scene_exposure, wb_gains, black_level = compute_scene_balance(
        npy_files, start=args.start, end=args.end, bands=args.bands, awb=args.awb
    )

    print(f"Scene Exposure {scene_exposure:.3f}")
    print(f"AWB {wb_gains}")
    print(f"Gamma {args.gamma}")
    print(f"White RGB {args.white_rgb}")
    print(f"Black Level {black_level}")

    for file_path in npy_files:
        base_name = os.path.basename(file_path)
        stem = os.path.splitext(base_name)[0]
        output_path = os.path.join(args.output_dir, f"{stem}.png")

        try:
            # 1. Load the numpy cube
            spectral_cube = np.load(file_path)

            # 2. Convert to float RGB in range [0.0, 1.0]
            rgb_float = spectrum_to_rgb(
                spectral_cube,
                start=args.start,
                end=args.end,
                bands=args.bands,
                exposure=scene_exposure,
                apply_gamma=args.gamma,
                white_rgb=args.white_rgb,
                wb_gains=wb_gains,
                black_level=black_level,
            )

            # 3. Scale to [0, 255] and cast to uint8 for saving
            rgb_uint8 = (np.clip(rgb_float, 0.0, 1.0) * 255).astype(np.uint8)

            # 4. OpenCV expects BGR color ordering, so we swap RGB -> BGR
            bgr_image = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)

            # 5. Save the image
            cv2.imwrite(output_path, bgr_image)
            print(f"  └─ Saved: {stem}.png")

        except Exception as e:
            print(f"  [ERROR] Failed to process {base_name}: {e}")

    print("\n✅ All RGB conversions complete!")


if __name__ == "__main__":
    main()
