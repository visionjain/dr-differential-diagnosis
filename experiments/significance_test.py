from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2_contingency, wilcoxon


def mcnemar_test(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float]:
    correct_a = preds_a == labels
    correct_b = preds_b == labels
    n01 = int(((~correct_a) & correct_b).sum())   # a wrong, b right
    n10 = int((correct_a & (~correct_b)).sum())    # a right, b wrong
    table = np.array([[0, n01], [n10, 0]])
    # Use exact McNemar (chi2 with continuity correction)
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10 + 1e-8)
    from scipy.stats import chi2 as chi2_dist
    p_value = 1 - chi2_dist.cdf(chi2, df=1)
    return float(chi2), float(p_value)


def wilcoxon_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> Tuple[float, float]:
    diff = scores_a - scores_b
    if np.all(diff == 0):
        return 0.0, 1.0
    stat, p = wilcoxon(diff, alternative="greater", zero_method="wilcox")
    return float(stat), float(p)


def run_significance_tests(
    our_preds: np.ndarray,
    baseline_preds_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    results_dir: str = "results",
) -> Dict[str, Any]:
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    all_results = {}
    print("\n── Statistical Significance Tests (McNemar) ──")
    print(f"{'Comparison':<45} {'χ²':>8} {'p-value':>10} {'Significant':>12}")
    print("─" * 80)

    for baseline_name, baseline_preds in baseline_preds_dict.items():
        chi2, p = mcnemar_test(our_preds, baseline_preds, labels)
        significant = p < 0.05
        all_results[baseline_name] = {
            "chi2": round(chi2, 4),
            "p_value": round(p, 6),
            "significant_p05": significant,
        }
        marker = "✓ (p<0.05)" if significant else "✗"
        print(f"{'Proposed vs ' + baseline_name:<45} {chi2:>8.3f} {p:>10.4f} {marker:>12}")

    out_path = Path(results_dir) / "significance_tests.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")
    return all_results


def _load_preds_from_checkpoint(checkpoint_path: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F
    from dataset import get_dataloaders
    from models.backbone import HybridDRModel
    from models.ordinal import ordinal_logits_to_probs

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    use_ordinal = ckpt.get("use_ordinal", False)
    temperature = ckpt.get("temperature")

    model_type = ckpt.get("type", "hybrid")
    if model_type == "simple_cnn":
        sys.path.insert(0, str(Path(__file__).parent.parent / "baselines"))
        from simple_cnn import SimpleCNNBaseline
        model = SimpleCNNBaseline().to(device)
    elif model_type == "simple_vit":
        sys.path.insert(0, str(Path(__file__).parent.parent / "baselines"))
        from simple_vit import SimpleViTBaseline
        model = SimpleViTBaseline().to(device)
    else:
        model = HybridDRModel(num_classes=5, use_ordinal=use_ordinal).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_loader = get_dataloaders(data_dir, batch_size=16, num_workers=4, use_slic=False)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            if temperature:
                logits = logits / max(temperature, 0.05)
            if use_ordinal:
                probs = ordinal_logits_to_probs(logits)
            else:
                probs = F.softmax(logits, dim=1)
            all_preds.extend(probs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())
    return np.array(all_preds), np.array(all_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--our_checkpoint", required=True, help="Full model checkpoint")
    parser.add_argument("--baseline_checkpoints", nargs="+", required=True,
                        help="List of baseline checkpoint paths")
    parser.add_argument("--baseline_names", nargs="+", required=True,
                        help="Names for each baseline (same order)")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    our_preds, labels = _load_preds_from_checkpoint(args.our_checkpoint, args.data_dir)
    baseline_dict = {}
    for name, ckpt_path in zip(args.baseline_names, args.baseline_checkpoints):
        b_preds, _ = _load_preds_from_checkpoint(ckpt_path, args.data_dir)
        baseline_dict[name] = b_preds

    run_significance_tests(our_preds, baseline_dict, labels, args.results_dir)
