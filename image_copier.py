import shutil
from pathlib import Path


files_to_copy = [
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000016060615162315000014136_0_2.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000016092615121555800000316_0_5.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018041214145149600012481_0_3.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018061314194273300010613_0_5.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.64297.30000016090916124555900007513_0_26.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.64297.30000016093016070344800010691_0_11.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.73938.30050017090807203289800000063_0_0.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.64297.30000017032416090552900000000_0_11.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.75487.30000016070714192493100000147_0_14.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.66859.30050015021314363359400000000_0_48.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018051514191893200023268_0_18.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000018051514191893200023268_0_25.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.73938.30050018022607230149800002288_0_1.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.64297.30000017012319542880700000000_0_0.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000017012515364735400005747_0_0.nii.gz",
    "train##luna16_training_1.3.6.1.4.1.14519.5.2.1.6279.6001.319009811633846643966578282371_0.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.75487.30000018050414350973600041847_0_27.nii.gz",
    "train##ldct_training_1.3.12.2.1107.5.1.4.60120.30000016042515182698000000959_0_21.nii.gz"
]

# Source folders
source_folders = [
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/s2_seg_crop_lung_nodule_stage_1_nodulewise_cropped_image_TrD/178315178443941472"),
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/lung_seg_crop_lung_nodule_segmentation_lung_seg_crop_TrD/178315178480905440"),
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/veins_seg_crop_lung_nodule_segmentation_veins_crop_TrD/178476174680175136"),
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/arteries_seg_crop_lung_nodule_segmentation_arteries_crop_TrD/178476168232210304"),
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/airways_wall_seg_crop_lung_nodule_segmentation_airways_wall_crop_TrD/178478753373197728"),
    Path("/radraid2/mwahianwar/dissertation/sa2/dev/v2_0_0_main_miccai/airways_seg_crop_lung_nodule_segmentation_airways_crop_TrD/178478753403894784")
    # Path("folder_C")
]

# Destination folders
destination_folders = [
    Path("input_images"),
    Path("lung_segs"),
    Path("vessel_segs"),
    Path("artery_segs"),
    Path("airway_wall_segs"),
    Path("airway_segs")
]

for src, dst in zip(source_folders, destination_folders):
    dst.mkdir(exist_ok=True)

    for filename in files_to_copy:
        source_file = src / filename
        destination_file = dst / filename

        if source_file.exists():
            shutil.copy2(source_file, destination_file)
        else:
            print(f"Missing: {source_file}")