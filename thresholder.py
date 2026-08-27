import SimpleITK as sitk
import numpy as np
from pathlib import Path
from skimage.morphology import remove_small_objects
from skimage.morphology import remove_small_holes
from scipy.ndimage import binary_erosion, binary_dilation
from scipy import ndimage
from skimage.filters import frangi

# input_path = "input_images/train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000016060615162315000014136_0_2.nii.gz"
# output_path = "output_images/test_1.nii.gz"

input_folder = Path("input_images")
output_folder = Path("thresholds_low")
output_folder.mkdir(exist_ok=True)

# frangi_output_folder = Path("output_frangi_test")
# frangi_output_folder.mkdir(exist_ok=True)


lung_segs_folder = "lung_segs"
vessel_segs_folder = "vessel_segs"

# lower = -200
# upper = 150
#low
gg_lower = -1000
gg_upper = -700
#-700 - -200 mid
# -200 - 150 high




filenames = [image_path.name for image_path in input_folder.glob("*.nii.gz")]

# for image_path in input_folder.glob("*.nii.gz"):
for filename in filenames:
    # continue
    # Read the image
    image = sitk.ReadImage("input_images/" + filename)
    # lung_seg = sitk.ReadImage(lung_segs_folder + "/" + filename)
    # vessel_seg = sitk.ReadImage(vessel_segs_folder + "/" + filename)

    # Convert to NumPy array
    image_np = sitk.GetArrayFromImage(image)
    # lung_seg_np = sitk.GetArrayFromImage(lung_seg)
    # vessel_seg_np = sitk.GetArrayFromImage(vessel_seg)

    #try to remove small vessels so we can ignore them
    # vessel_seg_np = remove_small_objects(vessel_seg_np.astype(bool), max_size=600)


    # # vesselness
    # vesselness = frangi(
    #     image_np,
    #     sigmas=range(1,8),
    #     black_ridges=False
    # )
  
    # vessel_mask = vesselness > 0.18



    # Create np array mask
    # mask_np = ((image_np >= lower) & (image_np <= upper) | (image_np >= gg_lower) & (image_np <= gg_upper)).astype(np.uint8)
    mask_np = (image_np >= gg_lower) & (image_np <= gg_upper).astype(np.uint8)


    # and with lung seg, vesselness mask, and vessel seg
    # mask_np = (mask_np & lung_seg_np).astype(np.uint8)
    # mask_np = (mask_np & ~vessel_mask).astype(np.uint8)
    # mask_np = (mask_np & ~vessel_seg_np).astype(bool)

    # create a backup of the mask in case its deleted by erosion
    # mask_backup = mask_np.copy()

    # erode and dilate to attempt to remove vessels
    # if (np.count_nonzero(mask_np) > 4000):
    #     mask_np = binary_erosion(mask_np, iterations = 1)
    #     mask_np = remove_small_holes(mask_np.astype(bool),max_size=800)

    #     mask_np = binary_dilation(mask_np, iterations = 1)
    #     # print("blahblah")

   
    

    # gaussian blurring
    # mask_np = ndimage.gaussian_filter(mask_np.astype(float), sigma=1)
    # mask_np = mask_np > 0.5



    # # remove small objects 
    # mask_np = remove_small_objects(mask_np.astype(bool), max_size=600)
    # # remove small holes
    # mask_np = remove_small_holes(mask_np.astype(bool),max_size=800)


    # # restore the mask if it got deleted in erosion
    # if (np.count_nonzero(mask_np) == 0):
    #     mask_np = mask_backup
    #     # remove small objects 
    #     mask_np = remove_small_objects(mask_np.astype(bool), max_size=600)
    #     # remove small holes
    #     mask_np = remove_small_holes(mask_np.astype(bool),max_size=500)
    
    
    # convert back to uint8
    mask_np = mask_np.astype(np.uint8)

    # vessel_mask = remove_small_objects(vessel_mask.astype(bool), max_size=600)
    # vessel_np = vessel_mask.astype(np.uint8)

    # Convert back to niifti
    # frangi_image = sitk.GetImageFromArray(vessel_np)
    # frangi_image.CopyInformation(image)

    mask_image = sitk.GetImageFromArray(mask_np)
    mask_image.CopyInformation(image)

    # Create output filename
    # output_name = filename.replace(".nii.gz", "") + "_threshold_high.nii.gz"
    output_name = filename
    output_path = output_folder / output_name

    # frangi_output_name = filename.replace(".nii.gz", "") + "_frangi.nii.gz"
    # frangi_output_path = frangi_output_folder / frangi_output_name

    # Save mask
    sitk.WriteImage(mask_image, str(output_path))
    # sitk.WriteImage(frangi_image, str(frangi_output_path))
    


    