"""
ensemble_eval.py — Combine multiple checkpoints via probability averaging.

Usage:
  python src/ensemble_eval.py \
    --checkpoints checkpoints/run2b_differential_lr/best_model.pt \
                  checkpoints/run3_b7_cbam/best_model.pt \
    --data_dir dataset/aptos \
    --use_tta --use_qwk_thresh
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule
from models.ordinal import ordinal_logits_to_probs, optimize_qwk_thresholds
from calibration.temperature import compute_ece, compute_mce
from calibration.conformal import APSConformalPredictor, DeferralMechanism


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ensemble evaluation of multiple DR checkpoints")
    p.add_argument("--checkpoints", nargs="+", required=True, help="Paths to checkpoint files")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--aps_coverage", type=float, default=0.9)
    p.add_argument("--use_tta", action="store_true", help="8-view test-time augmentation")
    p.add_argument("--use_qwk_thresh", action="store_true", help="Optimize QWK decision thresholds on val set")
    p.add_argument("--weights", nargs="+", type=float, default=None,
                   help="Per-checkpoint weights for weighted averaging (default: uniform)")
    p.add_argument("--out", type=str, default=None, help="Save results JSON to path")
    return p.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_probs_single(checkpoint_path: str, data_dir: str, batch_size: int,
                         num_workers: int, device: torch.device, use_tta: bool):
    """Load one checkpoint and return (val_probs, test_probs, val_labels, test_labels)."""
    import torchvision.transforms.functional as TF

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    use_ordinal = checkpoint.get("use_ordinal", False)
    temperature = checkpoint.get("temperature", 1.0)
    backbone = checkpoint.get("backbone", "resnet18")
    img_size = checkpoint.get("img_size", 224)
    use_cbam = checkpoint.get("use_cbam", False)

    _, val_loader, test_loader, _ = get_dataloaders(
        data_dir, batch_size, num_workers, img_size=img_size, use_slic=False
    )

    model = HybridDRModel(
        num_classes=5, use_ordinal=use_ordinal,
        backbone_type=backbone, img_size=img_size, use_cbam=use_cbam,
    ).to(device)
    # Strip torch.compile prefix if present
    state = checkpoint["model_state"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    tta_ops = [
        lambda x: x,
        lambda x: TF.hflip(x),
        lambda x: TF.vflip(x),
        lambda x: TF.hflip(TF.vflip(x)),
        lambda x: TF.rotate(x, 90),
        lambda x: TF.rotate(x, 180),
        lambda x: TF.rotate(x, 270),
        lambda x: TF.hflip(TF.rotate(x, 90)),
    ] if use_tta else [lambda x: x]

    def _collect(loader):
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                batch_probs = []
                for aug in tta_ops:
                    aug_imgs = torch.stack([aug(img) for img in images])
                    logits, _, _, _ = model(aug_imgs)
                    logits = logits / max(temperature, 0.05)
                    if use_ordinal:
                        probs = ordinal_logits_to_probs(logits).cpu().numpy()
                    else:
                        probs = torch.softmax(logits, dim=1).cpu().numpy()
                    batch_probs.append(probs)
                all_probs.append(np.mean(batch_probs, axis=0))
                all_labels.extend(labels.tolist())
        return np.concatenate(all_probs), np.array(all_labels)

    print(f"  [{Path(checkpoint_path).parent.name}] backbone={backbone}, img={img_size}px, T={temperature:.3f}, cbam={use_cbam}")
    val_probs, val_labels = _collect(val_loader)
    test_probs, test_labels = _collect(test_loader)
    return val_probs, test_probs, val_labels, test_labels


def main() -> None:
    args = parse_args()
    device = get_device()

    weights = args.weights
    if weights is None:
        weights = [1.0] * len(args.checkpoints)
    weights = np.array(weights, dtype=np.float32)
    weights /= weights.sum()

    print(f"\nEnsemble of {len(args.checkpoints)} checkpoints (TTA={'on' if args.use_tta else 'off'}):")
    all_val_probs, all_test_probs = [], []
    val_labels = test_labels = None

    for ckpt in args.checkpoints:
        vp, tp, vl, tl = collect_probs_single(ckpt, args.data_dir, args.batch_size,
                                               args.num_workers, device, args.use_tta)
        all_val_probs.append(vp)
        all_test_probs.append(tp)
        if val_labels is None:
            val_labels, test_labels = vl, tl

    # Weighted average
    val_probs = sum(w * p for w, p in zip(weights, all_val_probs))
    test_probs = sum(w * p for w, p in zip(weights, all_test_probs))

    # QWK threshold calibration on val set
    if args.use_qwk_thresh:
        thresholds = optimize_qwk_thresholds(
            torch.from_numpy(val_probs), torch.from_numpy(val_labels)
        )
        grade_range = torch.arange(5, dtype=torch.float32)
        expected_grades = (torch.from_numpy(test_probs) * grade_range).sum(dim=1).numpy()
        test_preds = np.digitize(expected_grades, thresholds.numpy()).clip(0, 4)
        print(f"[QWK thresholds: {thresholds.numpy().round(3)}]")
    else:
        test_preds = test_probs.argmax(axis=1)

    accuracy = (test_preds == test_labels).mean()
    macro_f1 = f1_score(test_labels, test_preds, average="macro", zero_division=0)
    kappa = cohen_kappa_score(test_labels, test_preds, weights="quadratic")
    ece = compute_ece(test_probs, test_labels)
    mce = compute_mce(test_probs, test_labels)

    # Per-class F1
    per_class_f1 = f1_score(test_labels, test_preds, average=None, zero_division=0)

    # Conformal prediction
    aps = APSConformalPredictor()
    aps.calibrate(val_probs, val_labels, coverage=args.aps_coverage)
    prediction_sets = aps.predict(test_probs)
    coverage = aps.coverage_rate(prediction_sets, test_labels)
    avg_set_size = aps.average_set_size(prediction_sets)
    deferral_rate = sum(DeferralMechanism.should_defer(ps) for ps in prediction_sets) / len(prediction_sets)

    # Confusion matrix
    cm = confusion_matrix(test_labels, test_preds)

    grade_names = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]

    print("\n" + "=" * 65)
    print(f"ENSEMBLE RESULTS ({len(args.checkpoints)} models{', TTA' if args.use_tta else ''})")
    print("=" * 65)
    print(f"{'Accuracy':<35} {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"{'Macro F1':<35} {macro_f1:.4f}")
    print(f"{'Quadratic Weighted Kappa (QWK)':<35} {kappa:.4f}")
    print(f"{'ECE (↓)':<35} {ece:.4f}")
    print(f"{'MCE (↓)':<35} {mce:.4f}")
    print("-" * 65)
    print(f"{'APS Coverage (target)':<35} {args.aps_coverage:.2f}")
    print(f"{'APS Coverage (achieved)':<35} {coverage:.4f}")
    print(f"{'Avg Prediction Set Size':<35} {avg_set_size:.4f}")
    print(f"{'Deferral Rate':<35} {deferral_rate:.4f}")
    print("-" * 65)
    print("Per-class F1:")
    for i, (name, f) in enumerate(zip(grade_names, per_class_f1)):
        print(f"  Grade {i} ({name:<10}): {f:.4f}")
    print("-" * 65)
    print("Confusion matrix (rows=true, cols=pred):")
    header = "       " + "  ".join(f"{n[:4]:>6}" for n in grade_names)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {grade_names[i][:6]:<8}" + "  ".join(f"{v:>6}" for v in row))
    print("=" * 65)

    if args.out:
        results = {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "qwk": float(kappa),
            "ece": float(ece),
            "mce": float(mce),
            "aps_coverage": float(coverage),
            "avg_set_size": float(avg_set_size),
            "deferral_rate": float(deferral_rate),
            "per_class_f1": per_class_f1.tolist(),
            "confusion_matrix": cm.tolist(),
            "checkpoints": args.checkpoints,
            "use_tta": args.use_tta,
            "use_qwk_thresh": args.use_qwk_thresh,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
