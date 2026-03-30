import os
from glob import glob
from torch.utils.data import DataLoader

from monai.data import CacheDataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityRanged,
    Resized,
    RandRotate90d,
    RandFlipd,
    RandZoomd,
    RandGaussianNoised,
    EnsureTyped,
    Orientationd
)

def get_ct_dataloader_nojson(
    data_root: str,
    img_folder: str,
    spatial_size,
    batch_size: int,
    phase: str = "train",
    pattern: str = "*.nii*",
    cache_rate_train: float = 0.0,
    cache_rate_eval: float = 1.0,
    num_workers: int = 4,
    limit: int | None = None,
):

    img_dir = os.path.join(data_root, img_folder)
    if not os.path.isdir(img_dir):
        raise ValueError(f"Image folder not found: {img_dir}")

    paths = sorted(glob(os.path.join(img_dir, pattern)))
    if limit is not None:
        paths = paths[:limit]

    if len(paths) == 0:
        raise ValueError(f"No files found in {img_dir} with pattern={pattern}")

    data_dicts = [{"image": p} for p in paths]
    print(f"{phase.upper()} loader: {len(data_dicts)} CT files from {img_dir}")

    if phase == "train":
        transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),

            Orientationd(keys=["image"], axcodes="RAS"),

            ScaleIntensityRanged(keys=["image"], a_min=-500, a_max=1300, b_min=-1.0, b_max=1.0, clip=True),
            Resized(keys=["image"], spatial_size=spatial_size, mode="trilinear"),

            RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 2)),
            RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
            RandZoomd(keys=["image"], prob=0.3, min_zoom=0.9, max_zoom=1.1, mode="trilinear"),
            RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

            EnsureTyped(keys=["image"]),
        ])
        cache_rate = cache_rate_train
        shuffle = True
        bs = batch_size
    else:
        transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),

            Orientationd(keys=["image"], axcodes="RAS"),

            ScaleIntensityRanged(keys=["image"], a_min=-500, a_max=1300, b_min=-1.0, b_max=1.0, clip=True),
            Resized(keys=["image"], spatial_size=spatial_size, mode="trilinear"),
            EnsureTyped(keys=["image"]),
        ])
        cache_rate = cache_rate_eval
        shuffle = False
        bs = 1

    ds = CacheDataset(
        data=data_dicts,
        transform=transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    loader = DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader



def get_ct_dataloader_from_files(
    files: list, 
    spatial_size,
    batch_size: int,
    phase: str = "train",
    num_workers: int = 4,
    cache_rate: float = 0.0,
):
    if len(files) == 0:
        raise ValueError("Empty file list passed to dataloader")

    print(f"🔹 {phase.upper()} Loader : {len(files)} fichiers.")
    data_dicts = [{"image": p} for p in files]

    # Définition des Transforms
    # TRAIN : Avec Data Augmentation
    if phase == "train":
        transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRanged(keys=["image"], a_min=-500, a_max=1300, b_min=-1.0, b_max=1.0, clip=True),
            Resized(keys=["image"], spatial_size=spatial_size, mode="trilinear"),
            
            # Augmentations
            RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 2)),
            RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
            RandZoomd(keys=["image"], prob=0.3, min_zoom=0.9, max_zoom=1.1, mode="trilinear"),
            RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),
            
            EnsureTyped(keys=["image"]),
        ])
        shuffle = True
    
    # VAL / TEST : Pas d'augmentation, juste normalisation/resize
    else:
        transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRanged(keys=["image"], a_min=-500, a_max=1300, b_min=-1.0, b_max=1.0, clip=True),
            Resized(keys=["image"], spatial_size=spatial_size, mode="trilinear"),
            EnsureTyped(keys=["image"]),
        ])
        shuffle = False

    ds = CacheDataset(
        data=data_dicts,
        transform=transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader