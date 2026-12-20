from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class TemperatureScaling(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05)


def calibrate_temperature(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_ordinal: bool = False,
) -> TemperatureScaling:
    model.eval()

    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    # Always calibrate on CPU — LBFGS on MPS triggers AcceleratorError on some platforms.
    logits_cat = torch.cat(all_logits)
    labels_cat = torch.cat(all_labels)

    scaler = TemperatureScaling()  # CPU
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)

    if use_ordinal:
        from models.ordinal import ordinal_logits_to_probs
        criterion = nn.NLLLoss()

        def eval_step():
            optimizer.zero_grad()
            scaled = scaler(logits_cat)
            log_probs = torch.log(ordinal_logits_to_probs(scaled).clamp(min=1e-9))
            loss = criterion(log_probs, labels_cat)
            loss.backward()
            return loss
    else:
        criterion = nn.CrossEntropyLoss()

        def eval_step():
            optimizer.zero_grad()
            loss = criterion(scaler(logits_cat), labels_cat)
            loss.backward()
            return loss

    optimizer.step(eval_step)
    return scaler


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = predictions == labels

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def compute_mce(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = predictions == labels

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    mce = 0.0
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        mce = max(mce, abs(bin_acc - bin_conf))
    return float(mce)
