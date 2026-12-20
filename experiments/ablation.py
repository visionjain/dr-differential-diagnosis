from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "baselines"))

import argparse
import json
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from tqdm import tqdm

from calibration.conformal import APSConformalPredictor, DeferralMechanism
from calibration.temperature import TemperatureScaling, compute_ece
from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule
from models.ordinal import ordinal_logits_to_probs


ABLATION_CONFIGS: List[Dict[str, Any]] = [
    {"name": "A1: ResNet18 (Supervised)",      "model": "simple_cnn",  "use_ordinal": False, "use_calibration": False, "use_aps": False, "use_lesion": False, "checkpoint": "simple_cnn.pt"},
    {"name": "A2: ViT-Base (Supervised)",       "model": "simple_vit",  "use_ordinal": False, "use_calibration": False, "use_aps": False, "use_lesion": False, "checkpoint": "simple_vit.pt"},
    {"name": "A3: CNN+ViT Hybrid (No Cal)",     "model": "hybrid",      "use_ordinal": False, "use_calibration": False, "use_aps": False, "use_lesion": False, "checkpoint": "cnn_vit_nocal.pt"},
    {"name": "A4: + Ordinal Loss (CORN)",        "model": "hybrid",      "use_ordinal": True,  "use_calibration": False, "use_aps": False, "use_lesion": False, "checkpoint": "hybrid_ordinal.pt"},
    {"name": "A5: + Temperature Calibration",   "model": "hybrid",      "use_ordinal": True,  "use_calibration": True,  "use_aps": False, "use_lesion": False, "checkpoint": "best_model.pt"},
    {"name": "A6: + APS Deferral",              "model": "hybrid",      "use_ordinal": True,  "use_calibration": True,  "use_aps": True,  "use_lesion": False, "checkpoint": "best_model.pt"},
    {"name": "A7: + Lesion Heads (Full Model)", "model": "hybrid",      "use_ordinal": True,  "use_calibration": True,  "use_aps": True,  "use_lesion": True,  "checkpoint": "best_model.pt"},
]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(config: Dict, checkpoint_dir: Path, device: torch.device):
    ckpt_path = checkpoint_dir / config["checkpoint"]
    if not ckpt_path.exists():
        return None, None

    if config["model"] == "simple_cnn":
        from simple_cnn import SimpleCNNBaseline
        model = SimpleCNNBaseline().to(device)
    elif config["model"] == "simple_vit":
        from simple_vit import SimpleViTBaseline
        model = SimpleViTBaseline().to(device)
    else:
        model = HybridDRModel(num_classes=5, use_ordinal=config["use_ordinal"]).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    lesion_module = None
    if config["use_lesion"] and "lesion_state" in ckpt:
        lesion_module = LesionAttributionModule(in_channels=512).to(device)
        lesion_module.load_state_dict(ckpt["lesion_state"])
        lesion_module.eval()

    return model, ckpt


def _collect_probs_labels(model, loader, device: torch.device, use_ordinal: bool, temperature: Optional[float]) -> tuple[np.ndarray, np.ndarray]:
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs

            if temperature is not None:
                logits = logits / max(temperature, 0.05)

            if use_ordinal:
                probs = ordinal_logits_to_probs(logits).cpu().numpy()
            else:
                probs = F.softmax(logits, dim=1).cpu().numpy()

            all_probs.append(probs)
            all_labels.extend(labels.tolist())

    return np.concatenate(all_probs), np.array(all_labels)


def _evaluate_config(
    config: Dict,
    checkpoint_dir: Path,
    data_dir: str,
    device: torch.device,
    coverage: float = 0.9,
) -> Optional[Dict[str, Any]]:
    model, ckpt = _load_model(config, checkpoint_dir, device)
    if model is None:
        warnings.warn(f"Checkpoint not found for {config['name']}, skipping.")
        return None

    _, val_loader, test_loader, _ = get_dataloaders(data_dir, batch_size=16, num_workers=4, use_slic=False)

    temperature = ckpt.get("temperature") if config["use_calibration"] else None

    test_probs, test_labels = _collect_probs_labels(model, test_loader, device, config["use_ordinal"], temperature)
    preds = test_probs.argmax(axis=1)

    accuracy = float((preds == test_labels).mean())
    macro_f1 = float(f1_score(test_labels, preds, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(test_labels, preds, weights="quadratic"))

    result: Dict[str, Any] = {
        "name": config["name"],
        "accuracy": round(accuracy * 100, 2),
        "macro_f1": round(macro_f1, 4),
        "quadratic_kappa": round(kappa, 4),
    }

    if config["use_calibration"]:
        ece = compute_ece(test_probs, test_labels)
        result["ece"] = round(ece, 4)

    if config["use_aps"]:
        val_probs, val_labels = _collect_probs_labels(model, val_loader, device, config["use_ordinal"], temperature)
        aps = APSConformalPredictor()
        aps.calibrate(val_probs, val_labels, coverage=coverage)
        pred_sets = aps.predict(test_probs)
        result["coverage_rate"] = round(aps.coverage_rate(pred_sets, test_labels), 4)
        result["avg_set_size"] = round(aps.average_set_size(pred_sets), 3)
        deferred = sum(1 for s in pred_sets if DeferralMechanism.should_defer(s))
        result["deferral_rate"] = round(deferred / len(pred_sets) * 100, 2)

    return result


def run_ablation(
    data_dir: str,
    checkpoint_dir: str,
    results_dir: str,
    device: Optional[torch.device] = None,
    coverage: float = 0.9,
) -> List[Dict]:
    if device is None:
        device = _get_device()

    ckpt_path = Path(checkpoint_dir)
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    all_results = []
    for config in ABLATION_CONFIGS:
        print(f"\nEvaluating: {config['name']}")
        result = _evaluate_config(config, ckpt_path, data_dir, device, coverage)
        if result:
            all_results.append(result)

    out_file = results_path / "ablation_results.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved ablation results to {out_file}")

    _print_ablation_table(all_results)
    return all_results


def _print_ablation_table(results: List[Dict]) -> None:
    cols = ["name", "accuracy", "macro_f1", "quadratic_kappa", "ece", "coverage_rate", "avg_set_size", "deferral_rate"]
    headers = ["Method", "Acc%", "F1", "Kappa", "ECE", "Cov.", "SetSz", "Def%"]
    widths = [38, 7, 7, 7, 7, 6, 6, 6]

    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print("\n── Ablation Study Results ──")
    print(header_line)
    print("─" * len(header_line))
    for r in results:
        row = []
        for col, w in zip(cols, widths):
            val = r.get(col, "—")
            row.append(str(val).ljust(w))
        print("  ".join(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--coverage", type=float, default=0.9)
    args = parser.parse_args()
    run_ablation(args.data_dir, args.checkpoint_dir, args.results_dir, coverage=args.coverage)
