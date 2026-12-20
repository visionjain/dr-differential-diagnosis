from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def get_top_k_hypotheses(
    probs_tensor: torch.Tensor,
    k: int = 3,
) -> List[Tuple[int, float]]:
    probs = probs_tensor.squeeze().detach().cpu()
    top_probs, top_idx = torch.topk(probs, k=min(k, len(probs)))
    return [(int(idx), float(prob)) for idx, prob in zip(top_idx, top_probs)]


class HypothesisGradCAM:
    def __init__(self, model: nn.Module, target_layer_name: str = "cnn.feature_extractor.7") -> None:
        self.model = model
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None

        target_layer = self._get_layer(target_layer_name)
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _get_layer(self, name: str) -> nn.Module:
        parts = name.split(".")
        layer = self.model
        for p in parts:
            layer = getattr(layer, p)
        return layer

    def _save_activation(self, module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(self, module: nn.Module, grad_in: tuple, grad_out: tuple) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate_cam_for_hypothesis(
        self,
        input_tensor: torch.Tensor,
        hypothesis_grade: int,
    ) -> np.ndarray:
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        outputs = self.model(input_tensor)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs

        self.model.zero_grad()
        score = logits[0, hypothesis_grade]
        score.backward()

        gradients = self._gradients[0]       # (C, H, W)
        activations = self._activations[0]   # (C, H, W)

        weights = gradients.mean(dim=(1, 2))  # (C,)
        cam = (weights[:, None, None] * activations).sum(dim=0)  # (H, W)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        cam_resized = np.array(
            Image.fromarray((cam_np * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
        ) / 255.0
        return cam_resized

    def generate_all_hypothesis_cams(
        self,
        input_tensor: torch.Tensor,
        top_k_grades: List[Tuple[int, float]],
    ) -> Dict[int, np.ndarray]:
        return {
            grade: self.generate_cam_for_hypothesis(input_tensor, grade)
            for grade, _ in top_k_grades
        }

    def overlay_cam_on_image(
        self,
        image_tensor: torch.Tensor,
        cam: np.ndarray,
        alpha: float = 0.4,
    ) -> Image.Image:
        import matplotlib.cm as cm

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = image_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)

        colormap = cm.get_cmap("jet")
        heatmap = colormap(cam)[:, :, :3]  # (H, W, 3), drop alpha

        blended = (1 - alpha) * img_np + alpha * heatmap
        blended = np.clip(blended, 0, 1)
        return Image.fromarray((blended * 255).astype(np.uint8))
