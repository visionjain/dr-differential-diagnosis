from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalHead(nn.Module):
    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, num_classes - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)  # (B, num_classes - 1)


def corn_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """CORN loss from Shi et al. 2022. Logits: (B, num_classes-1)."""
    sets = []
    n = num_classes - 1
    for i in range(n):
        label_mask = labels > i - 1
        logit_i = logits[label_mask, i:]
        y_i = (labels[label_mask] > i).float()
        sets.append((logit_i[:, 0], y_i))

    num_examples = 0
    loss = torch.zeros(1, device=logits.device)
    for logit_i, y_i in sets:
        if len(y_i) == 0:
            continue
        loss += F.binary_cross_entropy_with_logits(logit_i, y_i, reduction="sum")
        num_examples += len(y_i)

    return loss / max(num_examples, 1)


def huber_ordinal_loss(logits: torch.Tensor, labels: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """
    Huber loss on ordinal targets. Treats DR grades as continuous 0-4 values.
    More stable convergence than CORN on small datasets like APTOS.
    logits: (B, 1) — single regression output
    labels: (B,) — integer grades 0-4
    """
    preds = logits.squeeze(-1)
    targets = labels.float()
    return F.huber_loss(preds, targets, delta=delta)


def ordinal_logits_to_probs(logits: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """
    Converts CORN binary sub-task logits (B, num_classes-1) to grade probabilities (B, num_classes).
    P(Y=k) = P(Y>k-1) - P(Y>k), with P(Y>-1)=1 and P(Y>K-1)=0.
    """
    cum_probs = torch.sigmoid(logits)  # P(Y > k) for k=0..K-2, shape (B, K-1)

    # P(Y > k) chain: each rank's prob is conditional, multiply cumulatively
    cum_probs_chain = torch.cumprod(cum_probs, dim=1)  # (B, K-1)

    # P(Y=0) = 1 - P(Y>0)
    # P(Y=k) = P(Y>k-1) - P(Y>k)  for k=1..K-2
    # P(Y=K-1) = P(Y>K-2)
    p0 = 1.0 - cum_probs_chain[:, 0:1]
    p_mid = cum_probs_chain[:, :-1] - cum_probs_chain[:, 1:]
    p_last = cum_probs_chain[:, -1:]

    probs = torch.cat([p0, p_mid, p_last], dim=1)  # (B, num_classes)
    probs = probs.clamp(min=1e-8)
    return probs / probs.sum(dim=1, keepdim=True)


def optimize_qwk_thresholds(probs: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """
    Post-training QWK threshold calibration.
    Finds optimal thresholds on validation set to convert continuous predictions to grades.
    Returns thresholds (num_classes-1,) that maximize QWK.
    Adds ~1-3 QWK points vs argmax.
    """
    from scipy.optimize import minimize
    import numpy as np

    # Expected grade from ordinal probabilities
    grade_range = torch.arange(num_classes, dtype=torch.float32, device=probs.device)
    expected_grade = (probs * grade_range).sum(dim=1).cpu().numpy()
    true_grades = labels.cpu().numpy()

    def neg_qwk(thresholds):
        thresholds = sorted(thresholds)
        preds = np.digitize(expected_grade, thresholds)
        preds = np.clip(preds, 0, num_classes - 1)
        # QWK computation
        n = num_classes
        weights = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                weights[i, j] = (i - j) ** 2 / (n - 1) ** 2
        hist_true = np.bincount(true_grades, minlength=n).astype(float)
        hist_pred = np.bincount(preds, minlength=n).astype(float)
        conf_mat = np.zeros((n, n))
        for t, p in zip(true_grades, preds):
            conf_mat[t, p] += 1
        E = np.outer(hist_true, hist_pred) / len(true_grades)
        num = (weights * conf_mat).sum()
        den = (weights * E).sum()
        return num / max(den, 1e-9)  # return negative QWK (we minimize)

    init_thresholds = [(i + 0.5) for i in range(num_classes - 1)]
    result = minimize(neg_qwk, init_thresholds, method='Nelder-Mead',
                      options={'maxiter': 2000, 'xatol': 1e-4})
    return torch.tensor(sorted(result.x), dtype=torch.float32)
