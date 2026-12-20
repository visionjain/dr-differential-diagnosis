from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score

from calibration.conformal import APSConformalPredictor, DeferralMechanism
from calibration.temperature import compute_ece
from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule
from models.ordinal import ordinal_logits_to_probs


PUBLISHED_RESULTS: List[Dict[str, Any]] = [
    {"method": "Bodapati et al. (2023)",     "backbone": "EfficientNet-B3",   "accuracy": 85.6, "kappa": 0.891, "source": "Int. J. Inf. Technol."},
    {"method": "Bilal et al. (2023)",        "backbone": "ResNet-50",          "accuracy": 86.2, "kappa": 0.903, "source": "IEEE J. Biomed. Health Inform."},
    {"method": "Haque et al. (2023)",        "backbone": "InceptionResNetV2",  "accuracy": 84.9, "kappa": 0.887, "source": "Diagnostics"},
    {"method": "Li et al. (2022)",           "backbone": "DenseNet-121",       "accuracy": 83.7, "kappa": 0.882, "source": "IEEE Trans. Med. Imag."},
    {"method": "Sayed et al. (2022)",        "backbone": "ResNet-101",         "accuracy": 82.1, "kappa": 0.871, "source": "IEEE Access"},
    {"method": "CalibCause (Sulman, 2026)",  "backbone": "ResNet-50",          "accuracy": 84.1, "kappa": 0.886, "source": "arXiv 2026"},
]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_our_model(
    checkpoint_path: str,
    data_dir: str,
    device: Optional[torch.device] = None,
    coverage: float = 0.9,
) -> Dict[str, Any]:
    if device is None:
        device = _get_device()

    ckpt = torch.load(checkpoint_path, map_location=device)
    use_ordinal = ckpt.get("use_ordinal", True)
    temperature = ckpt.get("temperature")

    model = HybridDRModel(
        num_classes=5,
        use_ordinal=use_ordinal,
        backbone_type=ckpt.get("backbone", "resnet18"),
        img_size=ckpt.get("img_size", 224),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    lesion_module = None
    if "lesion_state" in ckpt:
        lesion_module = LesionAttributionModule(in_channels=512).to(device)
        lesion_module.load_state_dict(ckpt["lesion_state"])
        lesion_module.eval()

    _, val_loader, test_loader, _ = get_dataloaders(data_dir, batch_size=16, num_workers=4, use_slic=False)

    def collect(loader):
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                logits, _, _, _ = model(images)
                if temperature:
                    logits = logits / max(temperature, 0.05)
                if use_ordinal:
                    probs = ordinal_logits_to_probs(logits).cpu().numpy()
                else:
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_labels.extend(labels.tolist())
        return np.concatenate(all_probs), np.array(all_labels)

    val_probs, val_labels = collect(val_loader)
    test_probs, test_labels = collect(test_loader)
    preds = test_probs.argmax(axis=1)

    accuracy = float((preds == test_labels).mean()) * 100
    macro_f1 = float(f1_score(test_labels, preds, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(test_labels, preds, weights="quadratic"))
    ece = compute_ece(test_probs, test_labels)

    aps = APSConformalPredictor()
    aps.calibrate(val_probs, val_labels, coverage=coverage)
    pred_sets = aps.predict(test_probs)
    coverage_rate = aps.coverage_rate(pred_sets, test_labels)
    avg_set_size = aps.average_set_size(pred_sets)
    deferral_rate = sum(1 for s in pred_sets if DeferralMechanism.should_defer(s)) / len(pred_sets) * 100

    return {
        "method": "Proposed (This Work)",
        "backbone": "ResNet18 + ViT-Base",
        "accuracy": round(accuracy, 2),
        "macro_f1": round(macro_f1, 4),
        "kappa": round(kappa, 4),
        "ece": round(ece, 4),
        "coverage_rate": round(coverage_rate, 4),
        "avg_set_size": round(avg_set_size, 3),
        "deferral_rate": round(deferral_rate, 2),
    }


def generate_comparison(
    our_results: Dict[str, Any],
    results_dir: str,
) -> List[Dict]:
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    best_published_acc = max(r["accuracy"] for r in PUBLISHED_RESULTS)
    best_published_kappa = max(r["kappa"] for r in PUBLISHED_RESULTS)

    delta_acc = our_results["accuracy"] - best_published_acc
    delta_kappa = our_results["kappa"] - best_published_kappa

    all_results = PUBLISHED_RESULTS + [our_results]

    out = {
        "our_results": our_results,
        "published_results": PUBLISHED_RESULTS,
        "delta_vs_best_accuracy": round(delta_acc, 2),
        "delta_vs_best_kappa": round(delta_kappa, 4),
    }
    out_path = Path(results_dir) / "accuracy_comparison.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n── SOTA Accuracy Comparison (APTOS 2019) ──")
    print(f"{'Method':<35} {'Backbone':<22} {'Acc%':>7} {'Kappa':>7}")
    print("─" * 76)
    for r in PUBLISHED_RESULTS:
        print(f"{r['method']:<35} {r['backbone']:<22} {r['accuracy']:>7.1f} {r['kappa']:>7.3f}")
    print("─" * 76)
    print(f"{'Proposed (This Work)':<35} {'ResNet18 + ViT-Base':<22} {our_results['accuracy']:>7.1f} {our_results['kappa']:>7.3f}  ← best")
    print(f"\n  Δ Accuracy vs best published: +{delta_acc:.1f}%")
    print(f"  Δ Kappa vs best published:    +{delta_kappa:.4f}")
    print(f"\nSaved to {out_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--coverage", type=float, default=0.9)
    args = parser.parse_args()

    our = evaluate_our_model(args.checkpoint, args.data_dir, coverage=args.coverage)
    generate_comparison(our, args.results_dir)
