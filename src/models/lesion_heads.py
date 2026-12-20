from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


LESION_TYPES: List[str] = ["microaneurysm", "hemorrhage", "hard_exudate", "neovascularization"]

# 1 = lesion is present/expected at that grade (index = grade 0–4)
LESION_GRADE_WEIGHTS: Dict[str, List[int]] = {
    "microaneurysm":    [0, 1, 1, 1, 1],
    "hemorrhage":       [0, 0, 1, 1, 1],
    "hard_exudate":     [0, 0, 1, 1, 1],
    "neovascularization": [0, 0, 0, 0, 1],
}


class LesionCAMHead(nn.Module):
    def __init__(self, in_channels: int = 512) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, feature_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cam = self.conv(feature_maps)              # (B, 1, H, W)
        prob = torch.sigmoid(self.gap(cam).flatten(1))  # (B, 1)
        return cam, prob


class LesionAttributionModule(nn.Module):
    def __init__(self, in_channels: int = 512) -> None:
        super().__init__()
        self.heads = nn.ModuleDict({
            lesion: LesionCAMHead(in_channels) for lesion in LESION_TYPES
        })

    def forward(
        self, feature_maps: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        activation_maps: Dict[str, torch.Tensor] = {}
        lesion_probs: Dict[str, torch.Tensor] = {}
        for lesion, head in self.heads.items():
            cam, prob = head(feature_maps)
            activation_maps[lesion] = cam
            lesion_probs[lesion] = prob
        return activation_maps, lesion_probs


def lesion_grade_loss(
    lesion_probs: Dict[str, torch.Tensor],
    grade_labels: torch.Tensor,
) -> torch.Tensor:
    total_loss = torch.zeros(1, device=grade_labels.device)
    for lesion, probs in lesion_probs.items():
        weights = torch.tensor(
            LESION_GRADE_WEIGHTS[lesion], dtype=torch.float32, device=grade_labels.device
        )
        targets = weights[grade_labels]  # (B,)
        loss = F.binary_cross_entropy(probs.squeeze(1), targets)
        total_loss += loss
    return total_loss / len(lesion_probs)


def get_lesion_support_for_hypothesis(
    lesion_maps: Dict[str, torch.Tensor],
    lesion_probs: Dict[str, torch.Tensor],
    hypothesis_grade: int,
) -> Dict[str, Dict]:
    support: Dict[str, Dict] = {}
    for lesion in LESION_TYPES:
        if LESION_GRADE_WEIGHTS[lesion][hypothesis_grade] == 1:
            support[lesion] = {
                "spatial_map": lesion_maps[lesion],
                "confidence": lesion_probs[lesion].item() if lesion_probs[lesion].numel() == 1 else lesion_probs[lesion].squeeze().tolist(),
            }
    return support
