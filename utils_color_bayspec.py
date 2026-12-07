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
    result = np.zeros_like(x)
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
    x_bar = x_bar_1931(wavelength)
    y_bar = y_bar_1931(wavelength)
    z_bar = z_bar_1931(wavelength)
    return np.stack([x_bar, y_bar, z_bar], axis=1)


class ColourSystem:
    def __init__(self, start=450, end=650, bands=21, cspace="sRGB"):
        wavelength = np.linspace(start, end, bands)
        self.cmf = compute_cmf_1931(wavelength)
        self.red, self.green, self.blue, self.white = COLOR_SPACE[cspace]
        self.M = np.vstack((self.red, self.green, self.blue)).T
        self.MI = np.linalg.inv(self.M)
        self.wscale = self.MI.dot(self.white)
        self.A = self.MI / self.wscale[:, np.newaxis]
        self._transform = self._compute_transform()

    def _compute_transform(self):
        XYZ = self.cmf
        RGB = XYZ @ self.A.T
        white_rgb = np.ones((1, XYZ.shape[0])) @ RGB
        RGB = RGB / white_rgb
        return RGB

    def spec_to_rgb(self, spec):
        return spec @ self._transform


_colour_system_cache = {}


def denoise_spectral_cube(spectrum, bands=21, d=5, sigma_color=0.05, sigma_space=5.0):
    """
    Apply an edge-preserving bilateral filter to each spectral band.
    Removes spatial noise BEFORE it gets flattened and amplified into RGB channels.
    """
    # Standardize shape to (row, column, bands)
    if spectrum.shape[0] == bands and len(spectrum.shape) == 3:
        cube = np.moveaxis(spectrum, 0, -1)
    else:
        cube = spectrum.copy()

    denoised_cube = np.zeros_like(cube)

    # Process band by band
    for b in range(cube.shape[-1]):
        band_data = cube[..., b].astype(np.float32)

        # cv2.bilateralFilter works strictly on 1 or 3 channel float32/uint8
        filtered_band = cv2.bilateralFilter(band_data, d, sigma_color, sigma_space)
        denoised_cube[..., b] = filtered_band

    # Revert to original shape if needed
    if spectrum.shape[0] == bands and len(spectrum.shape) == 3:
        denoised_cube = np.moveaxis(denoised_cube, -1, 0)

    return denoised_cube


def spectrum_to_rgb(spectrum, start=450, end=650, bands=21, apply_gamma=True):
    if spectrum.shape[0] == bands and len(spectrum.shape) == 3:
        spectrum = np.moveaxis(spectrum, 0, -1)

    assert spectrum.shape[-1] == bands, (
        f"Expected {bands} bands at the last dimension, got {spectrum.shape[-1]}"
    )

    original_shape = spectrum.shape
    spec_2d = spectrum.reshape(-1, bands)

    key = (start, end, bands)
    if key not in _colour_system_cache:
        _colour_system_cache[key] = ColourSystem(start=start, end=end, bands=bands)
    cs = _colour_system_cache[key]

    rgb_2d = cs.spec_to_rgb(spec_2d)
    rgb_2d = np.clip(rgb_2d, 0.0, 1.0)

    if apply_gamma:
        rgb_2d = np.where(
            rgb_2d < 0.0031308, 12.92 * rgb_2d, 1.055 * (rgb_2d ** (1.0 / 2.4)) - 0.055
        )

    rgb = rgb_2d.reshape(original_shape[:-1] + (3,))
    return rgb


def enhance_contrast(bgr_image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply CLAHE to the Luminance channel to boost contrast
    without causing color shifts or amplifying heavy noise.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    # Merge and convert back to BGR
    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    return enhanced_bgr


def main():
    parser = argparse.ArgumentParser(
        description="Convert Hyperspectral .npy cubes to standard RGB images with noise control."
    )
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start", type=float, default=400.87586751566)
    parser.add_argument("--end", type=float, default=1087.00316445256)
    parser.add_argument("--bands", type=int, default=141)
    parser.add_argument("--samples", type=int)

    # Pipeline tuning parameters
    parser.add_argument(
        "--denoise_sigma",
        type=float,
        default=0.05,
        help="Color variance for bilateral filter (lower = less blur).",
    )
    parser.add_argument(
        "--clahe_clip",
        type=float,
        default=2.0,
        help="Contrast limit for CLAHE enhancement.",
    )

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    splits = ["train", "val"]

    input_path = os.path.join(args.input_dir)
    npy_files = sorted(glob.glob(os.path.join(input_path, "*.npy")))[: args.samples]

    if not npy_files:
        return

    print(f"\n🚀 Found {len(npy_files)} files'. Starting RGB conversion...")

    for file_path in npy_files:
        base_name = os.path.basename(file_path)
        stem = os.path.splitext(base_name)[0]
        output_path = os.path.join(args.output_dir, f"{stem}.png")

        try:
            # 1. Load the numpy cube
            spectral_cube = np.load(file_path)

            # 2. Phase 1: Pre-conversion Spectral Denoising
            denoised_cube = denoise_spectral_cube(
                spectral_cube, bands=args.bands, sigma_color=args.denoise_sigma
            )

            # 3. Transform to RGB
            rgb_float = spectrum_to_rgb(
                denoised_cube, start=args.start, end=args.end, bands=args.bands
            )

            # 4. Format for OpenCV
            rgb_uint8 = (np.clip(rgb_float, 0.0, 1.0) * 255).astype(np.uint8)
            bgr_image = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)

            # 5. Phase 2: Post-conversion Contrast Enhancement
            final_bgr = enhance_contrast(bgr_image, clip_limit=args.clahe_clip)

            # 6. Save the image
            cv2.imwrite(output_path, final_bgr)
            print(f"  └─ Saved: {stem}.png")

        except Exception as e:
            print(f"  [ERROR] Failed to process {base_name}: {e}")

    print("\n✅ All RGB conversions complete!")


if __name__ == "__main__":
    main()
