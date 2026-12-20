from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score

from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule
from models.ordinal import ordinal_logits_to_probs
from calibration.temperature import TemperatureScaling, compute_ece, compute_mce
from calibration.conformal import APSConformalPredictor, DeferralMechanism


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate DR Differential Diagnosis Model")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--aps_coverage", type=float, default=0.9)
    p.add_argument("--use_tta", action="store_true", help="Test-time augmentation (8 flips+rotations, +1-2% QWK)")
    p.add_argument("--use_qwk_thresh", action="store_true", help="Optimize QWK thresholds on val set")
    return p.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_probs(model, loader, device, use_ordinal, temperature=1.0, use_tta=False):
    model.eval()
    all_probs, all_labels = [], []

    # TTA transforms: original + 7 flips/rotations
    import torchvision.transforms.functional as TF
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

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            batch_probs = []
            for aug in tta_ops:
                aug_images = torch.stack([aug(img) for img in images])
                logits, _, _, _ = model(aug_images)
                logits = logits / max(temperature, 0.05)
                if use_ordinal:
                    probs = ordinal_logits_to_probs(logits).cpu().numpy()
                else:
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                batch_probs.append(probs)
            # Average across TTA views
            avg_probs = np.mean(batch_probs, axis=0)
            all_probs.append(avg_probs)
            all_labels.extend(labels.tolist())
    return np.concatenate(all_probs), np.array(all_labels)


def main() -> None:
    args = parse_args()
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    use_ordinal = checkpoint.get("use_ordinal", False)
    temperature = checkpoint.get("temperature", 1.0)
    backbone = checkpoint.get("backbone", "resnet18")
    img_size = checkpoint.get("img_size", 224)
    use_cbam = checkpoint.get("use_cbam", False)

    _, val_loader, test_loader, _ = get_dataloaders(
        args.data_dir, args.batch_size, args.num_workers, img_size=img_size
    )

    model = HybridDRModel(num_classes=5, use_ordinal=use_ordinal, backbone_type=backbone, img_size=img_size, use_cbam=use_cbam).to(device)
    state = checkpoint["model_state"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    lesion_module = LesionAttributionModule(in_channels=model.cnn_feature_dim).to(device)
    lesion_module.load_state_dict(checkpoint["lesion_state"])

    # Collect probabilities
    val_probs, val_labels = collect_probs(model, val_loader, device, use_ordinal, temperature, use_tta=args.use_tta)
    test_probs, test_labels = collect_probs(model, test_loader, device, use_ordinal, temperature, use_tta=args.use_tta)

    # QWK threshold calibration (optional, +1-3 QWK points)
    if args.use_qwk_thresh:
        from models.ordinal import optimize_qwk_thresholds
        val_probs_t = torch.from_numpy(val_probs)
        val_labels_t = torch.from_numpy(val_labels)
        thresholds = optimize_qwk_thresholds(val_probs_t, val_labels_t)
        grade_range = torch.arange(5, dtype=torch.float32)
        expected_grades = (torch.from_numpy(test_probs) * grade_range).sum(dim=1).numpy()
        import scipy
        test_preds = np.digitize(expected_grades, thresholds.numpy()).clip(0, 4)
        print(f"[QWK thresholds: {thresholds.numpy().round(3)}]")
    else:
        test_preds = test_probs.argmax(axis=1)
    accuracy = (test_preds == test_labels).mean()
    macro_f1 = f1_score(test_labels, test_preds, average="macro", zero_division=0)
    kappa = cohen_kappa_score(test_labels, test_preds, weights="quadratic")
    ece = compute_ece(test_probs, test_labels)
    mce = compute_mce(test_probs, test_labels)

    # Conformal prediction
    aps = APSConformalPredictor()
    aps.calibrate(val_probs, val_labels, coverage=args.aps_coverage)
    prediction_sets = aps.predict(test_probs)
    coverage = aps.coverage_rate(prediction_sets, test_labels)
    avg_set_size = aps.average_set_size(prediction_sets)

    deferral = DeferralMechanism()
    deferral_rate = sum(deferral.should_defer(ps) for ps in prediction_sets) / len(prediction_sets)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"{'Accuracy':<30} {accuracy:.4f}")
    print(f"{'Macro F1':<30} {macro_f1:.4f}")
    print(f"{'Quadratic Kappa':<30} {kappa:.4f}")
    print(f"{'ECE (↓ better)':<30} {ece:.4f}")
    print(f"{'MCE (↓ better)':<30} {mce:.4f}")
    print("-" * 60)
    print(f"{'APS Coverage (target)':<30} {args.aps_coverage:.2f}")
    print(f"{'APS Coverage (achieved)':<30} {coverage:.4f}")
    print(f"{'Avg Prediction Set Size':<30} {avg_set_size:.4f}")
    print(f"{'Deferral Rate':<30} {deferral_rate:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
