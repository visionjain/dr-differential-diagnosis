from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


DR_GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


class APSConformalPredictor:
    def __init__(self) -> None:
        self.q_hat: float = 1.0
        self.coverage: float = 0.9

    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        coverage: float = 0.9,
    ) -> None:
        self.coverage = coverage
        n = len(cal_labels)
        scores = []
        for probs, label in zip(cal_probs, cal_labels):
            sorted_idx = np.argsort(probs)[::-1]
            cumsum = 0.0
            score = 1.0
            for rank, idx in enumerate(sorted_idx):
                cumsum += probs[idx]
                if idx == label:
                    score = cumsum - probs[idx] * np.random.uniform(0, 1)
                    break
            scores.append(score)

        level = np.ceil((n + 1) * coverage) / n
        self.q_hat = float(np.quantile(scores, min(level, 1.0)))

    def predict(self, test_probs: np.ndarray) -> List[List[int]]:
        prediction_sets = []
        for probs in test_probs:
            sorted_idx = np.argsort(probs)[::-1]
            pred_set = []
            cumsum = 0.0
            for idx in sorted_idx:
                pred_set.append(int(idx))
                cumsum += probs[idx]
                if cumsum >= self.q_hat:
                    break
            prediction_sets.append(pred_set)
        return prediction_sets

    def coverage_rate(
        self,
        prediction_sets: List[List[int]],
        true_labels: np.ndarray,
    ) -> float:
        covered = sum(
            int(label) in pred_set
            for pred_set, label in zip(prediction_sets, true_labels)
        )
        return covered / len(true_labels)

    def average_set_size(self, prediction_sets: List[List[int]]) -> float:
        return float(np.mean([len(s) for s in prediction_sets]))


class DeferralMechanism:
    @staticmethod
    def should_defer(prediction_set: List[int]) -> bool:
        return len(prediction_set) > 1

    @staticmethod
    def get_deferral_reason(
        prediction_set: List[int],
        calibrated_probs: np.ndarray,
    ) -> str:
        if len(prediction_set) == 1:
            grade = prediction_set[0]
            conf = calibrated_probs[grade] * 100
            return f"Model is confident: {DR_GRADE_LABELS[grade]} ({conf:.1f}%) — no deferral needed."

        parts = []
        for grade in prediction_set:
            conf = calibrated_probs[grade] * 100
            parts.append(f"{DR_GRADE_LABELS[grade]} ({conf:.1f}%)")

        competing = " and ".join(parts)
        return (
            f"Competing diagnoses {competing} within calibration threshold — "
            f"specialist review recommended."
        )
