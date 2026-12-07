import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Load RGB image and HSI data for frame 00008
rgb_img_path = '/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_rgb/frame_00008.png'
hsi_path = '/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_npy/frame_00008.npy'

rgb_img = mpimg.imread(rgb_img_path)
hsi_data = np.load(hsi_path)

# Define the target pixel using explicit NumPy convention: [row, column]
target_row = 330
target_col = 310

# Define spectral parameters
start_wavelength = 400.87586751566
end_wavelength = 1087.00316445256
num_bands = 141
wavelengths = np.linspace(start_wavelength, end_wavelength, num_bands)

# 1. Extract spectral signature using NumPy indexing: hsi_data[row, col]
pixel_spectrum = hsi_data[target_row, target_col, :]

# 2. Analyze Vegetation Health (NDVI)
red_target = 660.0  
nir_target = 850.0  

red_idx = np.argmin(np.abs(wavelengths - red_target))
nir_idx = np.argmin(np.abs(wavelengths - nir_target))

red_val = pixel_spectrum[red_idx]
nir_val = pixel_spectrum[nir_idx]
ndvi = (nir_val - red_val) / (nir_val + red_val + 1e-8)

print(f"Pixel Coordinates -> Row: {target_row}, Column: {target_col}")
print(f"Calculated NDVI (Vegetation Health Index): {ndvi:.4f}")

# Create a side-by-side plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: RGB Frame
axes[0].imshow(rgb_img)
# Matplotlib scatter expects (x, y) -> (Column, Row)
axes[0].scatter(target_col, target_row, color='red', marker='x', s=120, linewidth=2.5, 
                label=f'Pixel (Row: {target_row}, Col: {target_col})')
axes[0].set_title('RGB Frame 00008 with Corrected Pixel Mark')
axes[0].set_xlabel('Column (X)')
axes[0].set_ylabel('Row (Y)')
axes[0].legend(loc='upper right')

# Subplot 2: Spectral Signature
axes[1].plot(wavelengths, pixel_spectrum, color='saddlebrown', lw=1.5, label='Pixel Spectrum')
axes[1].axvline(wavelengths[red_idx], color='red', linestyle='--', label=f'Red (~660nm)')
axes[1].axvline(wavelengths[nir_idx], color='green', linestyle='--', label=f'NIR (~850nm)')
axes[1].set_title(f'Spectral Signature | NDVI: {ndvi:.3f}')
axes[1].set_xlabel('Wavelength (nm)')
axes[1].set_ylabel('Intensity / Reflectance')
axes[1].legend()
axes[1].grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()

output_filename = 'pinecone_frame_00008_rgb_and_spectrum_fixed.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"Corrected plot successfully saved to {output_filename}")

plt.show()




import numpy as np
import matplotlib.pyplot as plt

# Load the HSI numpy array
hsi_path = '/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_npy/frame_00008.npy'
hsi_data = np.load(hsi_path)

# Define spectral parameters
start_wavelength = 400.87586751566
end_wavelength = 1087.00316445256
num_bands = 141
wavelengths = np.linspace(start_wavelength, end_wavelength, num_bands)

# Find band indices for Red (~660 nm) and NIR (~850 nm)
red_target = 660.0  
nir_target = 850.0  

red_idx = np.argmin(np.abs(wavelengths - red_target))
nir_idx = np.argmin(np.abs(wavelengths - nir_target))

print(f"Selected Red Band (~{wavelengths[red_idx]:.2f} nm) Index: {red_idx}")
print(f"Selected NIR Band (~{wavelengths[nir_idx]:.2f} nm) Index: {nir_idx}")

# Extract Red and NIR 2D slices for the entire image
red_band = hsi_data[:, :, red_idx]
nir_band = hsi_data[:, :, nir_idx]

# Compute NDVI map across all pixels (adding a small epsilon to avoid division by zero)
epsilon = 1e-8
ndvi_map = (nir_band - red_band) / (nir_band + red_band + epsilon)

# Handle potential NaN or infinite values if background/black pixels exist
ndvi_map = np.nan_to_num(ndvi_map, nan=0.0, posinf=1.0, neginf=-1.0)

# Calculate global statistics
ndvi_min = np.min(ndvi_map)
ndvi_max = np.max(ndvi_map)
ndvi_mean = np.mean(ndvi_map)
ndvi_median = np.median(ndvi_map)
p25, p75 = np.percentile(ndvi_map, [25, 75])

print(f"\n--- NDVI Statistics Across Entire Image ---")
print(f"Min: {ndvi_min:.4f} | Max: {ndvi_max:.4f}")
print(f"Mean: {ndvi_mean:.4f} | Median: {ndvi_median:.4f}")
print(f"25th Percentile: {p25:.4f} | 75th Percentile: {p75:.4f}")

# Define Segmentation Ranges / Thresholds
# Non-vegetation / Background: < 0.0
# Low Vegetation / Sparse: 0.0 to 0.2
# Moderate Vegetation: 0.2 to 0.4
# Dense / Healthy Vegetation: > 0.4
bins = [-1.0, 0.0, 0.2, 0.4, 1.0]
labels = ['Background / Non-Veg (< 0.0)', 'Low / Sparse (0.0 - 0.2)', 'Moderate (0.2 - 0.4)', 'Healthy / Dense (> 0.4)']

segmented_mask = np.digitize(ndvi_map, bins) - 1
segmented_mask = np.clip(segmented_mask, 0, len(labels) - 1)

total_pixels = ndvi_map.size
print("\n--- NDVI Segmentation Breakdown ---")
for i, label in enumerate(labels):
    count = np.sum(segmented_mask == i)
    percentage = (count / total_pixels) * 100
    print(f"{label}: {count} pixels ({percentage:.2f}%)")

# Plotting the NDVI Map and Segmentation Histogram
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: Spatial NDVI Map
im = axes[0].imshow(ndvi_map, cmap='RdYlGn', vmin=-0.2, vmax=0.8)
axes[0].set_title('Full Image NDVI Map')
axes[0].set_xlabel('Column (X)')
axes[0].set_ylabel('Row (Y)')
fig.colorbar(im, ax=axes[0], label='NDVI Value')

# Subplot 2: NDVI Histogram & Thresholds
axes[1].hist(ndvi_map.ravel(), bins=50, color='forestgreen', alpha=0.7, edgecolor='black')
axes[1].axvline(0.0, color='gray', linestyle='--', label='Threshold: 0.0 (Background)')
axes[1].axvline(0.2, color='orange', linestyle='--', label='Threshold: 0.2 (Low/Mod)')
axes[1].axvline(0.4, color='red', linestyle='--', label='Threshold: 0.4 (Dense)')
axes[1].set_title('NDVI Distribution & Segmentation Thresholds')
axes[1].set_xlabel('NDVI Value')
axes[1].set_ylabel('Pixel Count')
axes[1].legend(loc='upper right')
axes[1].grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()

# Save output figure
output_filename = 'pinecone_frame_00008_ndvi_segmentation.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"\nSegmentation plot successfully saved to {output_filename}")

plt.show()