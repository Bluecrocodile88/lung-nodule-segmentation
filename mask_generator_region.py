import SimpleITK as sitk
import numpy as np
from pathlib import Path
from skimage.morphology import remove_small_objects
from skimage.morphology import remove_small_holes
from scipy.ndimage import binary_erosion, binary_dilation
from scipy import ndimage
from skimage.filters import frangi
from scipy.ndimage import distance_transform_edt
from collections import deque

input_folder = Path("input_images")
output_folder = Path("output_masks_region_test")
output_folder.mkdir(exist_ok=True)

lung_segs_folder = "lung_segs"
vessel_segs_folder = "vessel_segs"

filenames = [image_path.name for image_path in input_folder.glob("*.nii.gz")]

for filename in filenames:
    print(filename)

    ct_image = sitk.ReadImage("input_images/" + filename)
    lung_image = sitk.ReadImage("lung_segs/" + filename)
    vessel_image = sitk.ReadImage("vessel_segs/" + filename)

    ct = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    lung_mask = sitk.GetArrayFromImage(lung_image).astype(bool)
    vessel_seg = sitk.GetArrayFromImage(vessel_image).astype(bool)
    lung_hu = ct[lung_mask]

    candidate = (
        lung_mask &
        (ct > -750) &
        (ct < -200)
    )

    labeled, num_components = ndimage.label(candidate)

    component_sizes = np.bincount(labeled.ravel())

    min_size = 20

    candidate_clean = np.zeros_like(candidate)

    for label in range(1, num_components + 1):
        if component_sizes[label] >= min_size:
            candidate_clean[labeled == label] = True

    components = []

    for label in range(1, num_components + 1):
        region = (labeled == label)

        size = region.sum()

        if size < min_size:
            continue

        max_hu = ct[region].max()
        mean_hu = ct[region].mean()

        components.append((label, size, mean_hu, max_hu))

    lung_distance = distance_transform_edt(lung_mask)

    for label, size, mean_hu, max_hu in components:

        region = (labeled == label)

        distance = distance_transform_edt(region)

        max_distance = distance.max()

        # Central portion of the component
        central = (
            region &
            (distance >= 0.7 * max_distance)
        )

        # Within that central portion, choose highest HU
        seed = np.unravel_index(
            np.argmax(np.where(central, ct, -np.inf)),
            ct.shape
        )

    
    def region_grow(
        ct,
        lung_mask,
        seed,
        hu_tolerance=80
    ):
        region = np.zeros_like(ct, dtype=bool)

        seed = tuple(seed)
        queue = deque([seed])
        region[seed] = True

        seed_hu = ct[seed]

        neighbors = [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1)
        ]

        while queue:

            z, y, x = queue.popleft()

            for dz, dy, dx in neighbors:

                nz = z + dz
                ny = y + dy
                nx = x + dx

                if (
                    nz < 0 or nz >= ct.shape[0] or
                    ny < 0 or ny >= ct.shape[1] or
                    nx < 0 or nx >= ct.shape[2]
                ):
                    continue

                if not lung_mask[nz, ny, nx]:
                    continue

                if region[nz, ny, nx]:
                    continue

                neighbor_hu = ct[nz, ny, nx]

                if abs(neighbor_hu - seed_hu) <= hu_tolerance:
                    region[nz, ny, nx] = True
                    queue.append((nz, ny, nx))

        return region

    # Run region growing
    image_center = np.array(ct.shape) / 2
    best_label = None
    best_seed = None
    best_distance = np.inf

    # Find the component closest to image center
    for label, size, mean_hu, max_hu in components:

        region = (labeled == label)
        coords = np.argwhere(region)

        # Distance of every voxel in this component from image center
        distances = np.linalg.norm(coords - image_center, axis=1)

        # Closest voxel in this component
        index = np.argmin(distances)

        component_seed = coords[index]
        component_distance = distances[index]

        # Keep the component whose closest voxel is closest to image center
        if component_distance < best_distance:
            best_distance = component_distance
            best_label = label
            best_seed = component_seed


    grown = region_grow(
        ct,
        lung_mask,
        best_seed,
        hu_tolerance=60,
        # max_seed_difference=120
    )

    grown = grown | (labeled == best_label)
   
    # remove small objects 
    grown = remove_small_objects(grown.astype(bool), max_size=600)
    grown = remove_small_holes(grown.astype(bool),max_size=800)

    lung_mask= binary_erosion(lung_mask, iterations = 2)

    # vesselness
    vesselness = frangi(
        grown,
        sigmas=range(1,6),
        black_ridges=False
    )
    vessel_mask = vesselness > 0.12
    
    grown = (grown & ~vessel_mask).astype(np.uint8)
    grown = (grown & ~vessel_seg)
    grown = grown & lung_mask
    grown = remove_small_objects(grown.astype(bool), max_size=200)
    grown = remove_small_holes(grown.astype(bool),max_size=600)
    

    labeled, num_components = ndimage.label(grown)

    image_center = np.array(grown.shape) / 2

    best_label = None
    best_distance = np.inf

    for label in range(1, num_components + 1):

        coords = np.argwhere(labeled == label)

        # Distance from every voxel in this component to image center
        distances = np.linalg.norm(coords - image_center, axis=1)

        # Closest voxel in this component
        min_distance = distances.min()

        if min_distance < best_distance:
            best_distance = min_distance
            best_label = label

    # Keep only the component closest to image center
    grown = labeled == best_label

    eroded = False
    if (grown.sum() > 700):
        print("component size: ", grown.sum())
        grown = binary_erosion(grown, iterations = 1)
        grown = remove_small_holes(grown.astype(bool),max_size=800)
        grown = remove_small_objects(grown.astype(bool), max_size=50)
        eroded = True

    labeled, num_components = ndimage.label(grown)

    image_center = np.array(grown.shape) / 2

    best_label = None
    best_distance = np.inf

    for label in range(1, num_components + 1):

        coords = np.argwhere(labeled == label)

        # Distance from every voxel in this component to image center
        distances = np.linalg.norm(coords - image_center, axis=1)

        # Closest voxel in this component
        min_distance = distances.min()

        if min_distance < best_distance:
            best_distance = min_distance
            best_label = label

    # Keep only the component closest to image center
    grown = labeled == best_label

    if (eroded):
        grown = binary_dilation(grown, iterations = 1)

    # trying to compensate for the tendency to undersegment by dilating
    if (grown.sum() < 300):
        grown = binary_dilation(grown, iterations = 1)


    grown_image = sitk.GetImageFromArray(grown.astype(np.uint8))

    # Preserve the original CT's spatial information
    grown_image.CopyInformation(ct_image)
    
    output_name = filename.replace(".nii.gz", "") + "_mask.nii.gz"
    output_path = output_folder / output_name

    # Save mask
    sitk.WriteImage(grown_image, str(output_path))