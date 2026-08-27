import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import math
from pathlib import Path

input_folder = Path("thresholds_low")

vessel_folder = Path("vessel_segs")
artery_folder = Path("artery_segs")
airway_wall_folder = Path("airway_wall_segs")
airway_folder = Path("airway_segs")
ct_folder = Path("input_images")

output_folder = Path("mask_overlay_low")
output_folder.mkdir(exist_ok=True)


for mask_path in input_folder.glob("*.nii.gz"):

    # Load mask
    mask = nib.load(mask_path).get_fdata()

    # Load corresponding CT
    # ct_path = ct_folder / mask_path.name.replace("_mask.nii.gz", ".nii.gz")
    ct_path = ct_folder / mask_path.name.replace("_treshold_high.nii.gz", ".nii.gz")
    # ct_path = ct_folder / mask_path.name

    # print(ct_path)
    # vessel_path = vessel_folder / mask_path.name.replace("_mask.nii.gz", ".nii.gz")
    # airway_path = airway_folder / mask_path.name.replace("_mask.nii.gz", ".nii.gz")
    # airway_wall_path = airway_wall_folder / mask_path.name.replace("_mask.nii.gz", ".nii.gz")
    # artery_path = artery_folder / mask_path.name.replace("_mask.nii.gz", ".nii.gz")



    if not ct_path.exists():
        print(f"CT not found for {mask_path.name}")
        continue

    ct = nib.load(ct_path).get_fdata()
    # vessel = nib.load(vessel_path).get_fdata()
    # airway = nib.load(airway_path).get_fdata()
    # airway_wall = nib.load(airway_wall_path).get_fdata()
    # artery = nib.load(artery_path).get_fdata()

    # All non-blank CT slices
    # slices = np.where(np.any(ct != 0, axis=(0, 1)))[0]
    slices = np.where(np.any(ct != 0, axis=(0, 1)))[0]
    cols = 3
    rows = math.ceil(len(slices) / cols)

    if rows == 0:
        print("no non-blank CT slices")
        continue

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 4 * rows)
    )

    axes = np.array(axes).ravel()

    # for ax, z in zip(axes, slices):

    #     # Original CT
    #     ax.imshow(
    #         ct[:, :, z],
    #         cmap="gray"
    #     )

    #     # Mask outline
    #     ax.contour(
    #         mask[:, :, z],
    #         levels=[0.5],
    #         colors="red",
    #         linewidths=3
    #     )

    #     ax.set_title(f"{z}")
    #     ax.axis("off")
    window_level = -600
    window_width = 1500

    vmin = window_level - window_width / 2
    vmax = window_level + window_width / 2
    for ax, z in zip(axes, slices):

        # Rotate 90 degrees
        ct_slice = np.rot90(ct[:, :, z])
        mask_slice = np.rot90(mask[:, :, z])
        # vessel_slice = np.rot90(vessel[:, :, z])
        # airway_slice = np.rot90(airway[:, :, z])
        # airway_wall_slice = np.rot90(airway_wall[:, :, z])
        # artery_slice = np.rot90(artery[:, :, z])

        # Mirror horizontally
        ct_slice = np.flipud(ct_slice)
        mask_slice = np.flipud(mask_slice)
        # vessel_slice = np.flipud(vessel_slice)
        # airway_slice = np.flipud(airway_slice)
        # airway_wall_slice = np.flipud(airway_wall_slice)
        # artery_slice = np.flipud(artery_slice)
        # CT
        ax.imshow(
            ct_slice,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
        )

        # Make mask explicitly binary
        mask_binary = mask_slice > 0

        # Filled mask overlay
        overlay = np.zeros((*mask_binary.shape, 4))
        # overlay[mask_binary] = [0.7, 0.4, 0.2, 0.5]  # red, 50% opacity
        overlay[mask_binary] = [1, 0, 0, 0.5]  # red, 50% opacity

        ax.imshow(overlay)

        # Mask outline
        # ax.contour(
        #     mask_slice,
        #     levels=[0.5],
        #     colors="aqua",
        #     linewidths=4
        # )

        # #vessels
        # ax.contour(
        #     vessel_slice,
        #     levels=[0.5],
        #     colors="red",
        #     linewidths=2
        # )

        # # arteries
        # ax.contour(
        #     artery_slice,
        #     levels=[0.5],
        #     colors="blue",
        #     linewidths=2
        # )

        # # airway walls
        # ax.contour(
        #     airway_wall_slice,
        #     levels=[0.5],
        #     colors="lime",
        #     linewidths=2
        # )

        # #airways
        # ax.contour(
        #     airway_slice,
        #     levels=[0.5],
        #     colors="yellow",
        #     linewidths=2
        # )        


        ax.set_title(f"{z}")
        ax.axis("off")

    # Hide unused axes
    for ax in axes[len(slices):]:
        ax.axis("off")

    output_name = mask_path.stem.replace(".nii", "") + "_overlay.png"
    output_path = output_folder / output_name

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved: {output_path}")