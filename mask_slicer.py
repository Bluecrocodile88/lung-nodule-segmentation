import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import math
from pathlib import Path

input_folder = Path("output_masks_region_test")
output_folder = Path("mask_slices")
output_folder.mkdir(exist_ok=True)


for image_path in input_folder.glob("*.nii.gz"):
   

    mask = nib.load(image_path).get_fdata()

    slices = np.where(mask.sum(axis=(0, 1)) > 0)[0]

    cols = 6
    rows = math.ceil(len(slices) / cols)
    if (rows == 0):
        print("no mask")
        
        continue    


    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = np.array(axes).ravel()

    for ax, z in zip(axes, slices):
        ax.imshow(mask[:, :, z], cmap="gray")
        ax.set_title(f"{z}")
        ax.axis("off")

    for ax in axes[len(slices):]:
        ax.axis("off")

    output_name = image_path.stem.replace(".nii", "") + "_slices.png"
    output_path = output_folder / output_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)