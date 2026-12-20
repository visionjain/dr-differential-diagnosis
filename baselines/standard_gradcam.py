from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import IDRiDLesionDataset
from models.lesion_heads import LESION_TYPES


class StandardGradCAM:
    """Standard Grad-CAM — generates a single heatmap for the top-1 predicted class only."""

    def __init__(self, model: nn.Module, target_layer_name: str = "cnn.feature_extractor.7") -> None:
        self.model = model
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None

        target_layer = self._get_layer(target_layer_name)
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _get_layer(self, name: str) -> nn.Module:
        parts = name.split(".")
        layer = self.model
        for p in parts:
            layer = getattr(layer, p)
        return layer

    def _save_activation(self, module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(self, module: nn.Module, grad_in: tuple, grad_out: tuple) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate(self, model: nn.Module, input_tensor: torch.Tensor, target_layer_name: str = "cnn.feature_extractor.7") -> np.ndarray:
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        outputs = self.model(input_tensor)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs

        predicted_class = logits.argmax(dim=1).item()
        self.model.zero_grad()
        logits[0, predicted_class].backward()

        gradients = self._gradients[0]       # (C, H, W)
        activations = self._activations[0]   # (C, H, W)
        weights = gradients.mean(dim=(1, 2))
        cam = (weights[:, None, None] * activations).sum(dim=0)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        cam_resized = np.array(
            Image.fromarray((cam_np * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
        ) / 255.0
        return cam_resized


def _compute_iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    intersection = (pred_mask * gt_mask).sum().item()
    union = (pred_mask + gt_mask).clamp(0, 1).sum().item()
    return intersection / (union + 1e-8)


def _compute_f1(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    tp = (pred_mask * gt_mask).sum().item()
    fp = (pred_mask * (1 - gt_mask)).sum().item()
    fn = ((1 - pred_mask) * gt_mask).sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return 2 * precision * recall / (precision + recall + 1e-8)


def _cam_to_binary(cam: np.ndarray, threshold: float = 0.5) -> torch.Tensor:
    cam_t = torch.from_numpy(cam).float()
    return (cam_t > threshold).float()


def evaluate_on_idrid(
    model: nn.Module,
    image_dir: str,
    mask_base_dir: str,
    checkpoint_path: str,
    threshold: float = 0.5,
    target_layer_name: str = "cnn.feature_extractor.7",
) -> Dict[str, Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    grad_cam = StandardGradCAM(model, target_layer_name)
    dataset = IDRiDLesionDataset(image_dir=image_dir, mask_base_dir=mask_base_dir)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    per_lesion_iou: Dict[str, list] = {lt: [] for lt in LESION_TYPES}
    per_lesion_f1: Dict[str, list] = {lt: [] for lt in LESION_TYPES}

    for images, gt_masks in tqdm(loader, desc="StandardGradCAM on IDRiD"):
        images = images.to(device)
        cam_np = grad_cam.generate(model, images, target_layer_name)
        pred_mask = _cam_to_binary(cam_np, threshold)

        for lesion_type in LESION_TYPES:
            gt = gt_masks[lesion_type][0, 0]
            if gt.sum().item() == 0:
                continue
            per_lesion_iou[lesion_type].append(_compute_iou(pred_mask, gt))
            per_lesion_f1[lesion_type].append(_compute_f1(pred_mask, gt))

    grad_cam.remove_hooks()
    results: Dict[str, Dict[str, float]] = {}
    print("\n── Standard Grad-CAM Lesion Localization (IDRiD) ──")
    print(f"{'Lesion Type':<22} {'IoU':>8} {'F1':>8}")
    print("─" * 42)
    for lt in LESION_TYPES:
        if not per_lesion_iou[lt]:
            continue
        mean_iou = float(np.mean(per_lesion_iou[lt]))
        mean_f1 = float(np.mean(per_lesion_f1[lt]))
        results[lt] = {"iou": mean_iou, "f1": mean_f1}
        print(f"{lt:<22} {mean_iou:>8.4f} {mean_f1:>8.4f}")
    return results
