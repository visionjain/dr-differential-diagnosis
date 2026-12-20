from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from calibration.temperature import TemperatureScaling, calibrate_temperature, compute_ece, compute_mce
from dataset import get_dataloaders
from models.backbone import HybridDRModel
from models.ordinal import ordinal_logits_to_probs


class PlattScalingCalibrator:
    def __init__(self) -> None:
        self._clf = LogisticRegression(max_iter=1000, C=1.0)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> None:
        self._clf.fit(logits, labels)

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(logits)


class HistogramBinningCalibrator:
    def __init__(self, n_bins: int = 15) -> None:
        self.n_bins = n_bins
        self._bin_accs: np.ndarray = np.array([])
        self._bin_boundaries: np.ndarray = np.array([])

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> None:
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        accuracies = (predictions == labels).astype(float)
        self._bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        self._bin_accs = np.zeros(self.n_bins)
        for i, (lo, hi) in enumerate(zip(self._bin_boundaries[:-1], self._bin_boundaries[1:])):
            mask = (confidences > lo) & (confidences <= hi)
            self._bin_accs[i] = accuracies[mask].mean() if mask.sum() > 0 else (lo + hi) / 2

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        confidences = probs.max(axis=1)
        scaled = np.zeros_like(probs)
        for i, (lo, hi) in enumerate(zip(self._bin_boundaries[:-1], self._bin_boundaries[1:])):
            mask = (confidences > lo) & (confidences <= hi)
            if mask.sum() > 0:
                scale = self._bin_accs[i] / (confidences[mask].mean() + 1e-8)
                scaled[mask] = probs[mask] * scale
                row_sums = scaled[mask].sum(axis=1, keepdims=True)
                scaled[mask] /= (row_sums + 1e-8)
        # For any rows not assigned, keep original
        assigned = (scaled.sum(axis=1) > 0)
        scaled[~assigned] = probs[~assigned]
        return scaled


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_logits_probs(model, loader, device, use_ordinal, temperature=None):
    all_logits, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            if temperature:
                cal_logits = logits / max(temperature, 0.05)
            else:
                cal_logits = logits
            if use_ordinal:
                probs = ordinal_logits_to_probs(cal_logits).cpu().numpy()
            else:
                probs = F.softmax(cal_logits, dim=1).cpu().numpy()
            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs)
            all_labels.extend(labels.tolist())
    return np.concatenate(all_logits), np.concatenate(all_probs), np.array(all_labels)


def run_calibration_comparison(
    model: HybridDRModel,
    val_loader,
    test_loader,
    device: torch.device,
    use_ordinal: bool = True,
    temperature_val: Optional[float] = None,
    results_dir: str = "results",
) -> Dict[str, Any]:
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    val_logits, val_probs_uncal, val_labels = _collect_logits_probs(model, val_loader, device, use_ordinal)
    test_logits, test_probs_uncal, test_labels = _collect_logits_probs(model, test_loader, device, use_ordinal)

    results: List[Dict] = []

    # Uncalibrated
    ece_u = compute_ece(test_probs_uncal, test_labels)
    mce_u = compute_mce(test_probs_uncal, test_labels)
    results.append({"method": "Uncalibrated", "ece": round(ece_u, 4), "mce": round(mce_u, 4)})

    # Platt scaling
    platt = PlattScalingCalibrator()
    platt.fit(val_logits, val_labels)
    test_probs_platt = platt.calibrate(test_logits)
    ece_p = compute_ece(test_probs_platt, test_labels)
    mce_p = compute_mce(test_probs_platt, test_labels)
    results.append({"method": "Platt Scaling", "ece": round(ece_p, 4), "mce": round(mce_p, 4)})

    # Histogram binning
    hb = HistogramBinningCalibrator()
    hb.fit(val_probs_uncal, val_labels)
    test_probs_hb = hb.calibrate(test_probs_uncal)
    ece_h = compute_ece(test_probs_hb, test_labels)
    mce_h = compute_mce(test_probs_hb, test_labels)
    results.append({"method": "Histogram Binning", "ece": round(ece_h, 4), "mce": round(mce_h, 4)})

    # Temperature scaling (ours)
    if temperature_val is not None:
        if use_ordinal:
            from models.ordinal import ordinal_logits_to_probs as _o2p
            test_probs_ts = np.array([
                _o2p(torch.tensor(l).unsqueeze(0) / max(temperature_val, 0.05)).squeeze(0).numpy()
                for l in test_logits
            ])
        else:
            test_probs_ts = np.array([
                F.softmax(torch.tensor(l) / max(temperature_val, 0.05), dim=0).numpy()
                for l in test_logits
            ])
        ece_t = compute_ece(test_probs_ts, test_labels)
        mce_t = compute_mce(test_probs_ts, test_labels)
        results.append({"method": "Temperature Scaling (Ours)", "ece": round(ece_t, 4), "mce": round(mce_t, 4)})

    out_path = Path(results_dir) / "calibration_comparison.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n── Calibration Comparison ──")
    print(f"{'Method':<30} {'ECE':>8} {'MCE':>8}")
    print("─" * 50)
    for r in results:
        marker = " ←" if "Ours" in r["method"] else ""
        print(f"{r['method']:<30} {r['ece']:>8.4f} {r['mce']:>8.4f}{marker}")
    print(f"\nSaved to {out_path}")
    return {"results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    device = _get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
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
    _, val_loader, test_loader, _ = get_dataloaders(args.data_dir, batch_size=16, num_workers=0,
                                                     img_size=ckpt.get("img_size", 224))
    run_calibration_comparison(model, val_loader, test_loader, device, use_ordinal, temperature, args.results_dir)
