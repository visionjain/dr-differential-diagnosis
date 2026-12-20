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

from calibration.conformal import APSConformalPredictor, DeferralMechanism
from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.ordinal import ordinal_logits_to_probs


class THRConformalPredictor:
    """Threshold-based conformal: include class if its probability exceeds a calibrated threshold."""

    def __init__(self) -> None:
        self.threshold: float = 0.5

    def calibrate(self, cal_probs: np.ndarray, cal_labels: np.ndarray, coverage: float = 0.9) -> None:
        scores = 1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels]
        n = len(cal_labels)
        level = np.ceil((n + 1) * coverage) / n
        self.threshold = 1.0 - float(np.quantile(scores, min(level, 1.0)))

    def predict(self, test_probs: np.ndarray) -> List[List[int]]:
        return [
            [int(i) for i, p in enumerate(probs) if p >= self.threshold] or [int(np.argmax(probs))]
            for probs in test_probs
        ]

    def coverage_rate(self, prediction_sets: List[List[int]], true_labels: np.ndarray) -> float:
        return sum(int(l) in s for s, l in zip(prediction_sets, true_labels)) / len(true_labels)

    def average_set_size(self, prediction_sets: List[List[int]]) -> float:
        return float(np.mean([len(s) for s in prediction_sets]))


class LACConformalPredictor:
    """Least Ambiguous Classifiers (HPS/LAC): include classes in descending probability order
    until cumulative probability ≥ 1 - alpha (threshold calibrated on val set)."""

    def __init__(self) -> None:
        self.q_hat: float = 1.0

    def calibrate(self, cal_probs: np.ndarray, cal_labels: np.ndarray, coverage: float = 0.9) -> None:
        scores = []
        for probs, label in zip(cal_probs, cal_labels):
            sorted_idx = np.argsort(probs)[::-1]
            cumsum = 0.0
            for idx in sorted_idx:
                cumsum += probs[idx]
                if idx == label:
                    scores.append(cumsum)
                    break
        n = len(cal_labels)
        level = np.ceil((n + 1) * coverage) / n
        self.q_hat = float(np.quantile(scores, min(level, 1.0)))

    def predict(self, test_probs: np.ndarray) -> List[List[int]]:
        prediction_sets = []
        for probs in test_probs:
            sorted_idx = np.argsort(probs)[::-1]
            pred_set, cumsum = [], 0.0
            for idx in sorted_idx:
                pred_set.append(int(idx))
                cumsum += probs[idx]
                if cumsum >= self.q_hat:
                    break
            prediction_sets.append(pred_set)
        return prediction_sets

    def coverage_rate(self, prediction_sets: List[List[int]], true_labels: np.ndarray) -> float:
        return sum(int(l) in s for s, l in zip(prediction_sets, true_labels)) / len(true_labels)

    def average_set_size(self, prediction_sets: List[List[int]]) -> float:
        return float(np.mean([len(s) for s in prediction_sets]))


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_probs(model, loader, device, use_ordinal, temperature=None):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            if temperature:
                logits = logits / max(temperature, 0.05)
            if use_ordinal:
                probs = ordinal_logits_to_probs(logits).cpu().numpy()
            else:
                probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.tolist())
    return np.concatenate(all_probs), np.array(all_labels)


def run_conformal_comparison(
    model: HybridDRModel,
    val_loader,
    test_loader,
    device: torch.device,
    use_ordinal: bool = True,
    temperature: Optional[float] = None,
    coverage_target: float = 0.9,
    results_dir: str = "results",
) -> Dict[str, Any]:
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    val_probs, val_labels = _collect_probs(model, val_loader, device, use_ordinal, temperature)
    test_probs, test_labels = _collect_probs(model, test_loader, device, use_ordinal, temperature)

    predictors = {
        "THR (Threshold)": THRConformalPredictor(),
        "LAC (HPS)": LACConformalPredictor(),
        "APS (Ours)": APSConformalPredictor(),
    }

    results = []
    for name, predictor in predictors.items():
        predictor.calibrate(val_probs, val_labels, coverage=coverage_target)
        pred_sets = predictor.predict(test_probs)
        cov = predictor.coverage_rate(pred_sets, test_labels)
        avg_sz = predictor.average_set_size(pred_sets)
        singleton_rate = sum(1 for s in pred_sets if len(s) == 1) / len(pred_sets)
        deferral_rate = sum(1 for s in pred_sets if DeferralMechanism.should_defer(s)) / len(pred_sets) * 100
        results.append({
            "method": name,
            "coverage_rate": round(cov, 4),
            "avg_set_size": round(avg_sz, 3),
            "singleton_rate": round(singleton_rate * 100, 2),
            "deferral_rate": round(deferral_rate, 2),
        })

    out_path = Path(results_dir) / "conformal_comparison.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n── Conformal Prediction Comparison (target coverage={coverage_target:.0%}) ──")
    print(f"{'Method':<22} {'Coverage':>9} {'Avg Set':>8} {'Singleton%':>11} {'Deferral%':>10}")
    print("─" * 64)
    for r in results:
        marker = " ←" if "Ours" in r["method"] else ""
        print(f"{r['method']:<22} {r['coverage_rate']:>9.4f} {r['avg_set_size']:>8.3f} {r['singleton_rate']:>10.1f}% {r['deferral_rate']:>9.1f}%{marker}")
    print(f"\nNote: Lower avg_set_size at same coverage = more efficient predictor.")
    print(f"Saved to {out_path}")
    return {"results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--coverage", type=float, default=0.9)
    args = parser.parse_args()

    device = _get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    use_ordinal = ckpt.get("use_ordinal", True)
    temperature = ckpt.get("temperature")
    model = HybridDRModel(num_classes=5, use_ordinal=use_ordinal).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _, val_loader, test_loader = get_dataloaders(args.data_dir, batch_size=16, num_workers=4, use_slic=False)
    run_conformal_comparison(model, val_loader, test_loader, device, use_ordinal, temperature, args.coverage, args.results_dir)
