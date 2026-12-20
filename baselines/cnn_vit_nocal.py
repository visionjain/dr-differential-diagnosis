from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import get_dataloaders
from models.backbone import HybridDRModel


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# CNNViTNoCal is just HybridDRModel with use_ordinal=False, no calibration applied.
# We re-export it under a clear name for ablation clarity.
CNNViTNoCal = HybridDRModel


def train_cnn_vit(
    data_dir: str,
    epochs: int = 15,
    lr: float = 1e-4,
    device: torch.device | None = None,
    save_path: str = "checkpoints/cnn_vit_nocal.pt",
) -> HybridDRModel:
    if device is None:
        device = _get_device()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, _ = get_dataloaders(data_dir, batch_size=16, num_workers=4, use_slic=True)

    model = HybridDRModel(num_classes=5, use_ordinal=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"CNNViT Epoch {epoch}/{epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _, _, _ = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = total = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _, _ = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
        val_acc = correct / total
        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        print(f"  Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "use_ordinal": False,
                "type": "cnn_vit_nocal",
            }, save_path)
            print(f"  → Saved (val_acc={val_acc:.4f})")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--save_path", default="checkpoints/cnn_vit_nocal.pt")
    args = parser.parse_args()
    train_cnn_vit(args.data_dir, args.epochs, save_path=args.save_path)
