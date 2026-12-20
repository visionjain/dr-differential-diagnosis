from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, update_bn
from tqdm import tqdm

try:
    from codecarbon import EmissionsTracker
    _CODECARBON_AVAILABLE = True
except ImportError:
    _CODECARBON_AVAILABLE = False

from dataset import get_dataloaders, get_combined_dataloaders
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule, lesion_grade_loss
from models.ordinal import corn_loss, ordinal_logits_to_probs
from calibration.temperature import calibrate_temperature, compute_ece


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DR Differential Diagnosis Model")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--idrid_image_dir", type=str, default=None, help="IDRiD Part B images dir (optional)")
    p.add_argument("--idrid_csv", type=str, default=None, help="IDRiD Part B labels CSV (optional)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--use_ordinal", action="store_true")
    p.add_argument("--simclr_weights", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--backbone", type=str, default="resnet18",
                   choices=["resnet18", "efficientnet_b4", "efficientnet_b5", "efficientnetv2_m", "convnext_base", "convnext_large"])
    p.add_argument("--img_size", type=int, default=224, help="Input image size (224, 380, 480, 600)")
    p.add_argument("--use_mixup", action="store_true", help="Enable MixUp augmentation")
    p.add_argument("--mixup_alpha", type=float, default=0.4)
    p.add_argument("--use_cutmix", action="store_true", help="Enable CutMix augmentation (randomly chosen over MixUp each batch)")
    p.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW weight decay (default 1e-2; use 1e-5 for small models)")
    p.add_argument("--use_swa", action="store_true", help="Stochastic Weight Averaging: average weights in final epochs to reduce oscillation")
    p.add_argument("--swa_start", type=int, default=40, help="Epoch to start SWA averaging (default 40 for 60-epoch runs — averages last 20 epochs)")
    p.add_argument("--warmup_epochs", type=int, default=3, help="Linear LR warmup epochs")
    p.add_argument("--freeze_vit", action="store_true",
                   help="Freeze ViT weights — recommended for small datasets like APTOS (3.6K images). "
                        "Prevents ViT overfitting; CNN+fusion layers still train. +2-4%% QWK expected.")
    p.add_argument("--vit_lr_scale", type=float, default=0.1,
                   help="LR multiplier for ViT params when not frozen. "
                        "Differential LR: ViT gets lr*vit_lr_scale, CNN+fusion get lr. "
                        "0.1 = ViT at 1e-5 when base lr=1e-4 (prevents catastrophic forgetting).")
    p.add_argument("--use_cbam", action="store_true",
                   help="Add CBAM channel+spatial attention to CNN branch (+1-2%% QWK on DR tasks).")
    return p.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """MixUp: interpolate between two random samples in the batch."""
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    batch_size = x.size(0)
    idx = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """CutMix: paste a random patch from one image into another."""
    lam = float(np.random.beta(alpha, alpha))
    batch_size, _, H, W = x.size()
    idx = torch.randperm(batch_size, device=x.device)
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h, cut_w = int(H * cut_ratio), int(W * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1, x2 = np.clip(cx - cut_w // 2, 0, W), np.clip(cx + cut_w // 2, 0, W)
    y1, y2 = np.clip(cy - cut_h // 2, 0, H), np.clip(cy + cut_h // 2, 0, H)
    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return mixed_x, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def evaluate(
    model: HybridDRModel,
    lesion_module: LesionAttributionModule,
    loader,
    device: torch.device,
    use_ordinal: bool,
    use_amp: bool = False,
) -> tuple[float, float, float]:
    model.eval()
    lesion_module.eval()
    correct = total = 0
    all_preds, all_labels = [], []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, _, _, _ = model(images)
            logits = logits.float()
            if use_ordinal:
                probs = ordinal_logits_to_probs(logits)
                preds = probs.argmax(dim=1)
            else:
                probs = torch.softmax(logits, dim=1)
                preds = probs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.append(probs.cpu().numpy())

    acc = correct / total
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    ece = compute_ece(np.concatenate(all_probs), np.array(all_labels))
    return acc, f1, ece


def train() -> None:
    args = parse_args()
    device = get_device()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    _use_amp = device.type in ('mps', 'cuda')
    _tracker = None
    if _CODECARBON_AVAILABLE:
        try:
            _tracker = EmissionsTracker(
                project_name="dr_differential_diagnosis",
                output_dir="experiments/sustainability",
                log_level="warning",
                country_iso_code="IND",
            )
            _tracker.start()
        except Exception:
            _tracker = None

    # Choose dataset loader
    if args.idrid_image_dir and args.idrid_csv:
        print(f"[train] Using combined APTOS + IDRiD Part B dataset")
        train_loader, val_loader, _, class_weights = get_combined_dataloaders(
            args.data_dir, args.idrid_image_dir, args.idrid_csv,
            args.batch_size, args.num_workers, args.img_size
        )
    else:
        train_loader, val_loader, _, class_weights = get_dataloaders(
            args.data_dir, args.batch_size, args.num_workers,
            img_size=args.img_size, use_slic=False,
        )

    model = HybridDRModel(
        num_classes=5,
        use_ordinal=args.use_ordinal,
        pretrained_simclr_path=args.simclr_weights,
        backbone_type=args.backbone,
        img_size=args.img_size,
        freeze_vit=args.freeze_vit,
        use_cbam=args.use_cbam,
    ).to(device)

    cnn_feature_dim = model.cnn_feature_dim  # capture before compile wraps the module

    # Capture ViT param identities BEFORE compile so we can split the optimizer
    _vit_param_ids = {id(p) for p in model.vit.parameters()}

    # torch.compile: ~20-40% faster forward+backward on PyTorch 2.x
    try:
        model = torch.compile(model)
        print("[train] torch.compile enabled")
    except Exception:
        print("[train] torch.compile unavailable, using eager mode")

    lesion_module = LesionAttributionModule(in_channels=cnn_feature_dim).to(device)

    # Differential LR: ViT gets lr*vit_lr_scale (gentle fine-tune), CNN+fusion get full lr
    if args.freeze_vit:
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(lesion_module.parameters()),
            lr=args.lr, weight_decay=args.weight_decay,
        )
    else:
        _vit_params = [p for p in model.parameters() if id(p) in _vit_param_ids]
        _other_params = [p for p in model.parameters() if id(p) not in _vit_param_ids]
        vit_lr = args.lr * args.vit_lr_scale
        print(f"[train] Differential LR — ViT: {vit_lr:.1e}, CNN+fusion: {args.lr:.1e}, WD: {args.weight_decay:.1e}")
        optimizer = torch.optim.AdamW([
            {"params": _vit_params, "lr": vit_lr},
            {"params": _other_params + list(lesion_module.parameters()), "lr": args.lr},
        ], weight_decay=args.weight_decay)

    # Warmup then cosine decay
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[args.warmup_epochs])

    ce_loss = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
    best_val_acc = 0.0

    # SWA: average model weights in final epochs to smooth out oscillation
    swa_model = AveragedModel(model) if args.use_swa else None

    for epoch in range(1, args.epochs + 1):
        model.train()
        lesion_module.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # MixUp / CutMix (plain tensor arithmetic, before autocast)
            _use_aug = epoch > args.warmup_epochs
            if _use_aug and (args.use_mixup or args.use_cutmix):
                use_cut = args.use_cutmix and (not args.use_mixup or np.random.rand() > 0.5)
                if use_cut:
                    inp, labels_a, labels_b, lam = cutmix_data(images, labels, args.mixup_alpha)
                else:
                    inp, labels_a, labels_b, lam = mixup_data(images, labels, args.mixup_alpha)
            else:
                inp, labels_a, labels_b, lam = images, labels, labels, 1.0

            # Forward in bfloat16 — 2.5× faster per image on MPS/CUDA
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=_use_amp):
                logits_fp, _, _, _ = model(inp)
                feature_maps = model.get_cnn_feature_maps()
                _, lesion_probs_fp = lesion_module(feature_maps)

            # Loss in float32 for numerical stability (CORN is sensitive to precision)
            logits = logits_fp.float()
            lesion_probs = {k: v.float() for k, v in lesion_probs_fp.items()}

            if args.use_ordinal:
                if _use_aug and lam < 1.0:
                    cls_loss = lam * corn_loss(logits, labels_a, num_classes=5) + \
                               (1 - lam) * corn_loss(logits, labels_b, num_classes=5)
                else:
                    cls_loss = corn_loss(logits, labels, num_classes=5)
            else:
                if _use_aug and lam < 1.0:
                    cls_loss = mixup_criterion(ce_loss, logits, labels_a, labels_b, lam)
                else:
                    cls_loss = ce_loss(logits, labels)

            l_loss = lesion_grade_loss(lesion_probs, labels)
            loss = cls_loss + 0.3 * l_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(lesion_module.parameters()), max_norm=1.0
            )
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        # SWA weight averaging after swa_start
        if args.use_swa and epoch >= args.swa_start:
            swa_model.update_parameters(model)

        val_acc, val_f1, ece = evaluate(model, lesion_module, val_loader, device, args.use_ordinal, use_amp=_use_amp)
        avg_loss = running_loss / len(train_loader)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} "
            f"| Val F1: {val_f1:.4f} | ECE: {ece:.4f} | LR: {lr_now:.2e}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "lesion_state": lesion_module.state_dict(),
                    "use_ordinal": args.use_ordinal,
                    "backbone": args.backbone,
                    "img_size": args.img_size,
                    "freeze_vit": args.freeze_vit,
                    "use_cbam": args.use_cbam,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                save_dir / "best_model.pt",
            )
            print(f"  → Saved best model (val_acc={val_acc:.4f})")

    # SWA finalisation: fix BatchNorm stats then save averaged model
    if args.use_swa:
        print("Updating SWA BatchNorm statistics...")
        update_bn(train_loader, swa_model, device=device)
        swa_acc, swa_f1, swa_ece = evaluate(swa_model.module, lesion_module, val_loader, device, args.use_ordinal, use_amp=_use_amp)
        print(f"SWA model — Val Acc: {swa_acc:.4f} | Val F1: {swa_f1:.4f} | ECE: {swa_ece:.4f}")
        # Save SWA model, keeping same metadata format as best_model.pt
        checkpoint = torch.load(save_dir / "best_model.pt", map_location=device)
        if swa_acc > checkpoint["val_acc"]:
            torch.save({**checkpoint, "model_state": swa_model.module.state_dict(), "val_acc": swa_acc, "swa": True},
                       save_dir / "best_model.pt")
            print(f"  → SWA model is better ({swa_acc:.4f} > {checkpoint['val_acc']:.4f}), replaced best_model.pt")
        else:
            torch.save({**checkpoint, "model_state": swa_model.module.state_dict(), "val_acc": swa_acc, "swa": True},
                       save_dir / "swa_model.pt")
            print(f"  → SWA saved to swa_model.pt (val_acc={swa_acc:.4f})")

    print("Calibrating temperature on validation set...")
    checkpoint = torch.load(save_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    temp_scaler = calibrate_temperature(model, val_loader, device, use_ordinal=args.use_ordinal)
    checkpoint["temperature"] = temp_scaler.temperature.item()
    torch.save(checkpoint, save_dir / "best_model.pt")
    print(f"  → Temperature = {temp_scaler.temperature.item():.4f}")

    if _tracker:
        emissions_kg = _tracker.stop()
        sustainability_dir = Path("experiments/sustainability")
        sustainability_dir.mkdir(parents=True, exist_ok=True)
        emissions_data = {
            "emissions_kg_co2": emissions_kg,
            "epochs": args.epochs,
            "backbone": args.backbone,
            "img_size": args.img_size,
            "best_val_acc": best_val_acc,
            "timestamp": str(datetime.now()),
        }
        (sustainability_dir / f"emissions_{args.backbone}.json").write_text(
            json.dumps(emissions_data, indent=2)
        )
        print(f"  → Carbon footprint: {emissions_kg:.4f} kg CO2eq "
              f"(saved to experiments/sustainability/emissions_{args.backbone}.json)")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
