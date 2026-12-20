from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.exposure import equalize_adapthist
from skimage.segmentation import slic
from skimage.util import img_as_float
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def ben_graham_preprocess(img: np.ndarray, sigmaX: int = 10) -> np.ndarray:
    """Ben Graham's preprocessing: subtract local mean, boosting lesion contrast."""
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE contrast enhancement — improves microaneurysm visibility."""
    img_float = img.astype(np.float32) / 255.0
    img_clahe = equalize_adapthist(img_float, clip_limit=0.03)
    return (img_clahe * 255).astype(np.uint8)


class BenGrahamTransform:
    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img)
        arr = ben_graham_preprocess(arr)
        arr = apply_clahe(arr)
        return Image.fromarray(arr)


def get_transforms(split: Literal["train", "val", "test"], img_size: int = 224) -> transforms.Compose:
    crop_size = img_size
    resize_size = int(img_size * 256 / 224)  # maintain same crop ratio
    if split == "train":
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomRotation(15),
            transforms.RandomCrop(crop_size),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.33)),
        ])
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def apply_slic(image_tensor: torch.Tensor, n_segments: int = 200) -> torch.Tensor:
    img_np = image_tensor.permute(1, 2, 0).numpy()
    # Denormalize before SLIC
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0, 1)

    segments = slic(img_as_float(img_np), n_segments=n_segments, compactness=10, channel_axis=2)
    out = img_np.copy()
    for seg_id in np.unique(segments):
        mask = segments == seg_id
        out[mask] = img_np[mask].mean(axis=0)

    out = (out - mean) / std
    return torch.from_numpy(out.transpose(2, 0, 1)).float()


class APTOSDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        df: pd.DataFrame,
        split: Literal["train", "val", "test"] = "train",
        use_slic: bool = False,
        img_size: int = 224,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.df = df.reset_index(drop=True)
        self.transform = get_transforms(split, img_size)
        self.use_slic = use_slic

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / f"{row['id_code']}.png"
        image = Image.open(img_path).convert("RGB")
        tensor = self.transform(image)
        if self.use_slic:
            tensor = apply_slic(tensor)
        return tensor, int(row["diagnosis"])


IDRID_LESION_DIRS = {
    "microaneurysm": "1. Microaneurysms",
    "hemorrhage": "2. Haemorrhages",
    "hard_exudate": "3. Hard Exudates",
    "soft_exudate": "4. Soft Exudates",
    "neovascularization": "5. Optic Disc",
}

IDRID_LESION_SUFFIXES = {
    "microaneurysm": "_MA",
    "hemorrhage": "_HE",
    "hard_exudate": "_EX",
    "soft_exudate": "_SE",
    "neovascularization": "_OD",
}


class IDRiDGradingDataset(Dataset):
    """IDRiD disease grading dataset (516 images, 5 grades)."""

    def __init__(
        self,
        image_dir: str,
        csv_path: str,
        split: Literal["train", "val", "test"] = "train",
        use_slic: bool = False,
        img_size: int = 224,
    ) -> None:
        self.image_dir = Path(image_dir)
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        self.df = df[["Image name", "Retinopathy grade"]].rename(
            columns={"Image name": "id_code", "Retinopathy grade": "diagnosis"}
        ).reset_index(drop=True)
        self.transform = get_transforms(split, img_size)
        self.use_slic = use_slic

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / f"{row['id_code']}.jpg"
        image = Image.open(img_path).convert("RGB")
        tensor = self.transform(image)
        if self.use_slic:
            tensor = apply_slic(tensor)
        return tensor, int(row["diagnosis"])


class IDRiDLesionDataset(Dataset):
    """IDRiD lesion segmentation dataset (81 images with pixel-level masks).

    Used to evaluate weakly-supervised lesion CAM heads against ground-truth masks.
    """

    def __init__(self, image_dir: str, mask_base_dir: str, split: str = "a. Training") -> None:
        self.image_dir = Path(image_dir)
        self.mask_base_dir = Path(mask_base_dir)
        self.split_dir = f"{split} Set"
        self.transform = get_transforms("val")
        self.mask_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        image_files = sorted(self.image_dir.glob("*.jpg"))
        self.image_ids = [f.stem for f in image_files]

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        img_id = self.image_ids[idx]
        image = Image.open(self.image_dir / f"{img_id}.jpg").convert("RGB")
        tensor = self.transform(image)

        masks = {}
        for lesion_type, subdir in IDRID_LESION_DIRS.items():
            suffix = IDRID_LESION_SUFFIXES[lesion_type]
            # Actual IDRiD structure: mask_base_dir / "a. Training Set" / lesion_dir / file.tif
            mask_path = self.mask_base_dir / self.split_dir / subdir / f"{img_id}{suffix}.tif"
            if mask_path.exists():
                mask = Image.open(mask_path).convert("L")
                mask_tensor = self.mask_transform(mask)
                masks[lesion_type] = (mask_tensor > 0).float()
            else:
                masks[lesion_type] = torch.zeros(1, 224, 224)

        return tensor, masks


def get_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    use_slic: bool = False,
    img_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    csv_path = os.path.join(data_dir, "train.csv")
    # Use cached (Ben Graham + CLAHE preprocessed) images if available
    cached_dir = os.path.join(data_dir, "train_images_cached")
    image_dir = cached_dir if os.path.isdir(cached_dir) else os.path.join(data_dir, "train_images")
    if image_dir == cached_dir:
        print(f"[dataset] Using preprocessed cache: {cached_dir}")
    else:
        print(f"[dataset] Cache not found — run src/cache_preprocessing.py first for faster training")

    df = pd.read_csv(csv_path)
    labels = df["diagnosis"].values

    train_idx, temp_idx = train_test_split(
        range(len(df)), test_size=0.30, stratify=labels, random_state=42
    )
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=2/3, stratify=temp_labels, random_state=42
    )

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    test_df = df.iloc[test_idx]

    train_ds = APTOSDataset(image_dir, train_df, split="train", use_slic=use_slic, img_size=img_size)
    val_ds = APTOSDataset(image_dir, val_df, split="val", use_slic=False, img_size=img_size)
    test_ds = APTOSDataset(image_dir, test_df, split="test", use_slic=False, img_size=img_size)

    # Weighted sampler to handle class imbalance (Grade 0 dominates APTOS)
    train_labels = train_df["diagnosis"].values
    class_counts = np.bincount(train_labels, minlength=5)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = torch.tensor([class_weights[l] for l in train_labels], dtype=torch.float)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # Class weights tensor for weighted loss
    loss_class_weights = torch.tensor(class_weights / class_weights.sum() * 5, dtype=torch.float)

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent)

    return train_loader, val_loader, test_loader, loss_class_weights


def get_combined_dataloaders(
    aptos_dir: str,
    idrid_image_dir: str,
    idrid_csv_path: str,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Combine APTOS 2019 + IDRiD Part B for training. Keeps APTOS val/test sets."""
    from torch.utils.data import ConcatDataset

    csv_path = os.path.join(aptos_dir, "train.csv")
    cached_dir = os.path.join(aptos_dir, "train_images_cached")
    image_dir = cached_dir if os.path.isdir(cached_dir) else os.path.join(aptos_dir, "train_images")

    df = pd.read_csv(csv_path)
    labels = df["diagnosis"].values

    train_idx, temp_idx = train_test_split(
        range(len(df)), test_size=0.30, stratify=labels, random_state=42
    )
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=2/3, stratify=temp_labels, random_state=42
    )

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    test_df = df.iloc[test_idx]

    aptos_train_ds = APTOSDataset(image_dir, train_df, split="train", img_size=img_size)
    val_ds = APTOSDataset(image_dir, val_df, split="val", img_size=img_size)
    test_ds = APTOSDataset(image_dir, test_df, split="test", img_size=img_size)

    # IDRiD Part B training data
    idrid_ds = IDRiDGradingDataset(idrid_image_dir, idrid_csv_path, split="train", img_size=img_size)
    combined_train_ds = ConcatDataset([aptos_train_ds, idrid_ds])

    print(f"[dataset] APTOS train: {len(aptos_train_ds)}, IDRiD Part B: {len(idrid_ds)}, Combined: {len(combined_train_ds)}")

    # Weighted sampler over combined dataset
    all_train_labels = list(train_df["diagnosis"].values) + [
        int(idrid_ds.df.iloc[i]["diagnosis"]) for i in range(len(idrid_ds))
    ]
    class_counts = np.bincount(all_train_labels, minlength=5)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = torch.tensor([class_weights[l] for l in all_train_labels], dtype=torch.float)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    loss_class_weights = torch.tensor(class_weights / class_weights.sum() * 5, dtype=torch.float)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(combined_train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader, test_loader, loss_class_weights
