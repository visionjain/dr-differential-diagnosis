from __future__ import annotations

from typing import Dict, List

import torch

from ..models.lesion_heads import LESION_GRADE_WEIGHTS, LESION_TYPES


CLINICAL_LESION_DESCRIPTIONS: Dict[tuple, str] = {
    ("microaneurysm", 1): "Small outpouchings of capillary walls; the earliest visible sign of DR.",
    ("microaneurysm", 2): "Microaneurysms indicate mild vascular damage consistent with moderate DR.",
    ("microaneurysm", 3): "Extensive microaneurysms reflecting significant microvascular compromise.",
    ("microaneurysm", 4): "Widespread microaneurysms alongside proliferative changes.",
    ("hemorrhage", 2): "Dot and blot hemorrhages from ruptured microaneurysms; moderate DR marker.",
    ("hemorrhage", 3): "Flame-shaped or blot hemorrhages in multiple quadrants; severe DR criterion.",
    ("hemorrhage", 4): "Pre-retinal or vitreous hemorrhage associated with neovascularization.",
    ("hard_exudate", 2): "Lipid deposits from leaking vessels; indicate macular edema risk.",
    ("hard_exudate", 3): "Extensive hard exudates suggest significant plasma leakage.",
    ("hard_exudate", 4): "Hard exudates adjacent to neovascular membranes.",
    ("neovascularization", 4): "New vessel formation on disc or elsewhere; defines proliferative DR. High risk of vitreous hemorrhage.",
}

GRADE_CLINICAL_SUMMARY: Dict[int, str] = {
    0: "No DR — no visible signs of diabetic retinopathy.",
    1: "Mild DR — microaneurysms only.",
    2: "Moderate DR — characterized by microaneurysms, hemorrhages, and hard exudates.",
    3: "Severe DR — extensive hemorrhages, venous beading, and intraretinal microvascular abnormalities.",
    4: "Proliferative DR — neovascularization, pre-retinal hemorrhage, or tractional changes.",
}


class HypothesisLesionReport:
    @staticmethod
    def build(
        hypothesis_grade: int,
        lesion_maps: Dict[str, torch.Tensor],
        lesion_probs: Dict[str, torch.Tensor],
        threshold: float = 0.5,
    ) -> Dict:
        supporting_lesions: List[Dict] = []

        for lesion in LESION_TYPES:
            if LESION_GRADE_WEIGHTS[lesion][hypothesis_grade] != 1:
                continue

            prob_tensor = lesion_probs[lesion]
            confidence = float(prob_tensor.squeeze().item())

            supporting_lesions.append({
                "type": lesion,
                "present": confidence >= threshold,
                "confidence": round(confidence, 4),
                "spatial_map": lesion_maps[lesion].detach().cpu(),
                "clinical_description": CLINICAL_LESION_DESCRIPTIONS.get(
                    (lesion, hypothesis_grade),
                    f"{lesion.replace('_', ' ').title()} associated with Grade {hypothesis_grade} DR.",
                ),
            })

        return {
            "grade": hypothesis_grade,
            "clinical_basis": GRADE_CLINICAL_SUMMARY[hypothesis_grade],
            "supporting_lesions": supporting_lesions,
        }
