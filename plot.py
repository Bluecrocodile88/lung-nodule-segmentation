import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# Input/output
nii_path = "input_images/train##ldct_training_1.3.12.2.1107.5.1.4.75487.30000018050414350973600041847_0_27.nii.gz"
output_path = "hu_histogram2.png"

# Load NIfTI
img = nib.load(nii_path)
hu = img.get_fdata()

# Flatten and remove invalid values
hu = hu[np.isfinite(hu)]

# Plot histogram
plt.figure(figsize=(10, 6))
plt.hist(hu, bins=200)
plt.xlabel("Hounsfield Units (HU)")
plt.ylabel("Voxel Count")
plt.title("Hounsfield Unit Distribution")

# Optional: focus on typical lung range
plt.xlim(-1100, 800)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved plot to {output_path}")