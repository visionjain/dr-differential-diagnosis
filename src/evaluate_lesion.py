"""Evaluates weakly-supervised lesion CAM heads against IDRiD pixel-level ground-truth masks.

Computes IoU and F1 per lesion type, demonstrating that grade-label-only supervision
produces spatially accurate lesion localization — the key experimental result for Claim 4.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from dataset import IDRiDLesionDataset
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule, LESION_TYPES


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cam_to_binary_mask(cam: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    upsampled = F.interpolate(cam_norm.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
    return (upsampled.squeeze() > threshold).float()


def compute_iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    intersection = (pred_mask * gt_mask).sum().item()
    union = (pred_mask + gt_mask).clamp(0, 1).sum().item()
    return intersection / (union + 1e-8)


def compute_f1(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    tp = (pred_mask * gt_mask).sum().item()
    fp = (pred_mask * (1 - gt_mask)).sum().item()
    fn = ((1 - pred_mask) * gt_mask).sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return 2 * precision * recall / (precision + recall + 1e-8)


def evaluate_lesion_localization(
    checkpoint_path: str,
    image_dir: str,
    mask_base_dir: str,
    threshold: float = 0.5,
    batch_size: int = 1,
    results_dir: str = "results",
) -> dict:
    import json
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    backbone_type = checkpoint.get("backbone", "resnet18")
    img_size = checkpoint.get("img_size", 224)
    model = HybridDRModel(
        num_classes=5,
        use_ordinal=checkpoint.get("use_ordinal", False),
        backbone_type=backbone_type,
        img_size=img_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    in_channels = model.cnn_feature_dim
    lesion_module = LesionAttributionModule(in_channels=in_channels).to(device)
    lesion_module.load_state_dict(checkpoint["lesion_state"])
    lesion_module.eval()

    dataset = IDRiDLesionDataset(image_dir=image_dir, mask_base_dir=mask_base_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    per_lesion_iou: dict[str, list[float]] = {lt: [] for lt in LESION_TYPES}
    per_lesion_f1: dict[str, list[float]] = {lt: [] for lt in LESION_TYPES}

    with torch.no_grad():
        for images, gt_masks in tqdm(loader, desc="Evaluating lesion localization"):
            images = images.to(device)
            _, _, _, _ = model(images)
            feature_maps = model.get_cnn_feature_maps()
            cam_maps, _ = lesion_module(feature_maps)

            for lesion_type in LESION_TYPES:
                # cam_maps[lesion_type] is (B, 1, H, W) — take [0, 0] for (H, W)
                cam = cam_maps[lesion_type][0, 0]
                gt = gt_masks[lesion_type][0, 0]  # (224, 224)

                if gt.sum().item() == 0:
                    continue

                pred_mask = cam_to_binary_mask(cam, threshold)
                per_lesion_iou[lesion_type].append(compute_iou(pred_mask, gt))
                per_lesion_f1[lesion_type].append(compute_f1(pred_mask, gt))

    results = {}
    print("\n── Lesion Localization Results (IDRiD) ──")
    print(f"{'Lesion Type':<22} {'IoU':>8} {'F1':>8} {'N':>6}")
    print("─" * 48)
    for lesion_type in LESION_TYPES:
        ious = per_lesion_iou[lesion_type]
        f1s = per_lesion_f1[lesion_type]
        if not ious:
            continue
        mean_iou = float(np.mean(ious))
        mean_f1 = float(np.mean(f1s))
        results[lesion_type] = {"iou": round(mean_iou, 4), "f1": round(mean_f1, 4), "n": len(ious)}
        print(f"{lesion_type:<22} {mean_iou:>8.4f} {mean_f1:>8.4f} {len(ious):>6}")

    all_ious = [v for vals in per_lesion_iou.values() for v in vals]
    all_f1s = [v for vals in per_lesion_f1.values() for v in vals]
    if all_ious:
        print("─" * 48)
        print(f"{'Mean (all lesions)':<22} {np.mean(all_ious):>8.4f} {np.mean(all_f1s):>8.4f}")

    # Save JSON for generate_tables.py
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(results_dir) / "lesion_ours.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate lesion CAM heads on IDRiD")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True,
                        help="IDRiD segmentation training images dir")
    parser.add_argument("--mask_dir", type=str, required=True,
                        help="IDRiD segmentation ground-truth masks base dir")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    evaluate_lesion_localization(
        checkpoint_path=args.checkpoint,
        image_dir=args.image_dir,
        mask_base_dir=args.mask_dir,
        threshold=args.threshold,
        results_dir=args.results_dir,
    )
