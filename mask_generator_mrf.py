import SimpleITK as sitk
import numpy as np
from pathlib import Path
from skimage.morphology import remove_small_objects
from skimage.morphology import remove_small_holes
from scipy.ndimage import binary_erosion, binary_dilation
from scipy import ndimage
from skimage.filters import frangi
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.mixture import GaussianMixture
import maxflow


# input_path = "input_images/train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000016060615162315000014136_0_2.nii.gz"
# output_path = "output_images/test_1.nii.gz"

input_folder = Path("input_images")
output_folder = Path("output_masks_refined_mrftest")
output_folder.mkdir(exist_ok=True)

lung_segs_folder = "lung_segs"
vessel_segs_folder = "vessel_segs"
#how important neighboring voxls are
lambda_pairwise = 1.0
#spatial term sensitivty to hu differences
sigma = 40.0

filenames = [image_path.name for image_path in input_folder.glob("*.nii.gz")]

# # for image_path in input_folder.glob("*.nii.gz"):
for filename in filenames:
        # Read the image
    ct_image = sitk.ReadImage("input_images/" + filename)
    lung_image = sitk.ReadImage(lung_segs_folder + "/" + filename)
    vessel_seg = sitk.ReadImage(vessel_segs_folder + "/" + filename)

    vessel_seg_np = sitk.GetArrayFromImage(vessel_seg)
    #try to remove small vessels so we can ignore them
    vessel_seg_np = remove_small_objects(vessel_seg_np.astype(bool), max_size=600)

    # ct_image = sitk.ReadImage(
    #     "input_images/train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018061314194273300010613_0_5.nii.gz"
    # )

    # lung_image = sitk.ReadImage(
    #     "lung_segs/train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018061314194273300010613_0_5.nii.gz"
    # )

    ct = sitk.GetArrayFromImage(ct_image)
    lung_mask = sitk.GetArrayFromImage(lung_image)

    
    # Get HU values inside the lung
    lung_hu = ct[lung_mask > 0]

    X = lung_hu.reshape(-1, 1)

    # -----------------------------
    # Fit GMM
    # -----------------------------

    gmm = GaussianMixture(
        n_components=3,
        random_state=42
    )

    gmm.fit(X)

    # Sort components by HU
    sorted_components = np.argsort(gmm.means_[:, 0])

    background_component = sorted_components[0]
    increased_component = sorted_components[1]
    high_density_component = sorted_components[2]

    # Print the components
    for name, component in [
        ("Background", background_component),
        ("Increased", increased_component),
        ("High density", high_density_component)
    ]:
        mean = gmm.means_[component, 0]
        std = np.sqrt(gmm.covariances_[component, 0, 0])
        weight = gmm.weights_[component]

        # print(
        #     f"{name}: "
        #     f"component={component}, "
        #     f"mean={mean:.2f}, "
        #     f"std={std:.2f}, "
        #     f"weight={weight:.3f}"
        # )


    # -----------------------------
    # Calculate unary costs
    # -----------------------------


    # Means and standard deviations
    background_mean = gmm.means_[background_component, 0]
    background_std = np.sqrt(
        gmm.covariances_[background_component, 0, 0]
    )

    increased_mean = gmm.means_[increased_component, 0]
    increased_std = np.sqrt(
        gmm.covariances_[increased_component, 0, 0]
    )

    ggn_mean = gmm.means_[high_density_component, 0]
    ggn_std = np.sqrt(
        gmm.covariances_[high_density_component, 0, 0]
    )

    background_dist = norm(
        loc=background_mean,
        scale=background_std
    )

    increased_dist = norm(
        loc=increased_mean,
        scale=increased_std
    )

    ggn_dist = norm(
        loc=ggn_mean,
        scale=ggn_std
    )

    p_g = (
        gmm.weights_[high_density_component]
        * ggn_dist.pdf(lung_hu)
    )

    # Non-GGN = background + increased-density components
    p_n = (
        gmm.weights_[background_component]
        * background_dist.pdf(lung_hu)
        +
        gmm.weights_[increased_component]
        * increased_dist.pdf(lung_hu)
    )


    # Convert probabilities to unary costs
    cost_g = -np.log(p_g + 1e-12)
    cost_n = -np.log(p_n + 1e-12)
    unary_ggn = cost_g < cost_n

    # print("Unary GGN voxels:", np.sum(unary_ggn))


    cost_g_volume = np.full(ct.shape, np.inf, dtype=np.float32)
    cost_n_volume = np.full(ct.shape, np.inf, dtype=np.float32)

    cost_g_volume[lung_mask > 0] = cost_g
    cost_n_volume[lung_mask > 0] = cost_n


    # X neighbors
    diff_x = ct[:, :, 1:] - ct[:, :, :-1]

    weight_x = np.exp(
        -(diff_x ** 2) / (2 * sigma ** 2)
    )

    # Y neighbors
    diff_y = ct[:, 1:, :] - ct[:, :-1, :]

    weight_y = np.exp(
        -(diff_y ** 2) / (2 * sigma ** 2)
    )

    # Z neighbors
    diff_z = ct[1:, :, :] - ct[:-1, :, :]

    weight_z = np.exp(
        -(diff_z ** 2) / (2 * sigma ** 2)
    )

    lung_x = (
        (lung_mask[:, :, 1:] > 0) &
        (lung_mask[:, :, :-1] > 0)
    )

    weight_x[~lung_x] = 0

    lung_y = (
        (lung_mask[:, 1:, :] > 0) &
        (lung_mask[:, :-1, :] > 0)
    )

    weight_y[~lung_y] = 0

    lung_z = (
        (lung_mask[1:, :, :] > 0) &
        (lung_mask[:-1, :, :] > 0)
    )

    weight_z[~lung_z] = 0


    # Create graph
    lung_indices = np.argwhere(lung_mask > 0)

    num_nodes = len(lung_indices)

    # print("Number of lung voxels:", num_nodes)

    graph = maxflow.Graph[float]()

    node_ids = graph.add_nodes(num_nodes)

    # Add unary costs to each lung voxel
    for i, (z, y, x) in enumerate(lung_indices):

        node = node_ids[i]

        graph.add_tedge(
            node,
            cost_g_volume[z, y, x],
            cost_n_volume[z, y, x]
        )

    # Create lookup from voxel coordinates to graph node IDs
    node_lookup = {
        tuple(coord): node_ids[i]
        for i, coord in enumerate(lung_indices)
    }

    # --------------------------------
    # Add X-direction pairwise edges
    # --------------------------------

    for i, (z, y, x) in enumerate(lung_indices):

        # Check that x+1 is inside the image
        if x + 1 >= ct.shape[2]:
            continue

        # Find the neighboring voxel
        neighbor_coord = (z, y, x + 1)

        # Skip if the neighboring voxel is not in the lung
        if neighbor_coord not in node_lookup:
            continue

        # Get graph node IDs
        node1 = node_ids[i]
        node2 = node_lookup[neighbor_coord]

        # Calculate pairwise weight
        weight = lambda_pairwise * weight_x[z, y, x]

        # Add edge between neighboring voxels
        graph.add_edge(
            node1,
            node2,
            weight,
            weight
        )
    # --------------------------------
    # Add Y-direction pairwise edges
    # --------------------------------

    for i, (z, y, x) in enumerate(lung_indices):

        # Check that y+1 is inside the image
        if y + 1 >= ct.shape[1]:
            continue

        # Find the neighboring voxel
        neighbor_coord = (z, y + 1, x)

        # Skip if the neighboring voxel is not in the lung
        if neighbor_coord not in node_lookup:
            continue

        # Get graph node IDs
        node1 = node_ids[i]
        node2 = node_lookup[neighbor_coord]

        # Calculate pairwise weight
        weight = lambda_pairwise * weight_y[z, y, x]

        # Add edge between neighboring voxels
        graph.add_edge(
            node1,
            node2,
            weight,
            weight
        )


    # --------------------------------
    # Add Z-direction pairwise edges
    # --------------------------------

    for i, (z, y, x) in enumerate(lung_indices):

        # Check that z+1 is inside the image
        if z + 1 >= ct.shape[0]:
            continue

        # Find the neighboring voxel
        neighbor_coord = (z + 1, y, x)

        # Skip if the neighboring voxel is not in the lung
        if neighbor_coord not in node_lookup:
            continue

        # Get graph node IDs
        node1 = node_ids[i]
        node2 = node_lookup[neighbor_coord]

        # Calculate pairwise weight
        weight = lambda_pairwise * weight_z[z, y, x]

        # Add edge between neighboring voxels
        graph.add_edge(
            node1,
            node2,
            weight,
            weight
        )

    flow = graph.maxflow()

    # print("Minimum energy:", flow)

    # Create empty MRF mask
    mrf_mask = np.zeros(ct.shape, dtype=np.uint8)

    # Extract graph-cut labels
    for i, (z, y, x) in enumerate(lung_indices):

        node = node_ids[i]

        if graph.get_segment(node) == 1:
            mrf_mask[z, y, x] = 1


        # --------------------------------
        # mask processing
        # --------------------------------
    # remove small objects 
    mrf_mask = remove_small_objects(mrf_mask.astype(bool), max_size=600)
    #     # vesselness
    vesselness = frangi(
        mrf_mask,
        sigmas=range(1,6),
        black_ridges=False
    )
    vessel_mask = vesselness > 0.18
    mrf_mask = (mrf_mask & ~vessel_mask).astype(np.uint8)
    mrf_mask = (mrf_mask & ~vessel_seg_np).astype(np.uint8)
    mrf_mask = remove_small_objects(mrf_mask.astype(bool), max_size=200)
    mrf_mask = remove_small_holes(mrf_mask.astype(bool),max_size=600)

    # labeled, num_components = ndimage.label(mrf_mask)

    # # Find size of each component
    # component_sizes = np.bincount(labeled.ravel())

    # # Ignore background (label 0)
    # component_sizes[0] = 0

    # # Find largest component
    # largest_component = component_sizes.argmax()

    # # Keep only largest component
    # mrf_mask = labeled == largest_component




    mrf_mask = mrf_mask.astype(np.uint8)

    

    mrf_image = sitk.GetImageFromArray(mrf_mask)

    mrf_image.CopyInformation(ct_image)

    sitk.WriteImage(
        mrf_image,
        "mrf_ggn_mask.nii.gz"
    )

    labels = gmm.predict(X) 
    component_map = np.full( ct.shape, -1, dtype=np.int8 ) 
    component_map[lung_mask > 0] = labels 
    ggn_component_mask = ( component_map == high_density_component ) 
    ggn_component_image = sitk.GetImageFromArray( ggn_component_mask.astype(np.uint8) ) 
    ggn_component_image.CopyInformation(ct_image) 
    sitk.WriteImage( ggn_component_image, "component_high_density_mask.nii.gz" )

 
    output_name = filename.replace(".nii.gz", "") + "_mask.nii.gz"
    output_path = output_folder / output_name

    # Save mask
    sitk.WriteImage(mrf_image, str(output_path))
    


    