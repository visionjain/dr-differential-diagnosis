from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.backbone import HybridDRModel
from models.lesion_heads import LesionAttributionModule
from models.ordinal import ordinal_logits_to_probs
from calibration.conformal import APSConformalPredictor, DeferralMechanism
from explanation.gradcam import HypothesisGradCAM, get_top_k_hypotheses
from explanation.lesion_attribution import HypothesisLesionReport
from rag.report import ClinicalReportGenerator


DR_GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

DR_GRADE_FULL = {
    0: "No Diabetic Retinopathy",
    1: "Mild Non-Proliferative DR",
    2: "Moderate Non-Proliferative DR",
    3: "Severe Non-Proliferative DR",
    4: "Proliferative DR",
}

# Backbone → GradCAM hook target. timm EfficientNet variants share conv_head.
_GRADCAM_TARGETS = {
    "resnet18":        "cnn.feature_extractor.7",
    "efficientnet_b4": "cnn.feature_extractor.conv_head",
    "efficientnetv2_m":"cnn.feature_extractor.conv_head",
}

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _make_preprocess(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def _format_human_summary(
    differential: List[Dict],
    lesion_reports: Dict[int, Dict],
    defer: bool,
    deferral_reason: str,
    clinical_text: Optional[str] = None,
) -> str:
    primary = differential[0]
    grade = primary["grade"]
    prob  = primary["probability"]

    lines = [
        "=" * 60,
        "  AI-ASSISTED DR ASSESSMENT REPORT",
        "=" * 60,
        f"  Primary Diagnosis : Grade {grade} — {DR_GRADE_FULL[grade]}",
        f"  Confidence        : {prob:.1%}",
    ]

    if len(differential) > 1:
        alts = [f"Grade {d['grade']} ({d['probability']:.0%})" for d in differential[1:]]
        lines.append(f"  Differential      : {', '.join(alts)}")

    lines.append("")

    # Lesion summary for primary grade
    lesion_data = lesion_reports.get(grade, {})
    supporting = [
        l for l in lesion_data.get("supporting_lesions", []) if l.get("present")
    ]
    if supporting:
        lines.append("  DETECTED LESION FINDINGS:")
        for l in supporting:
            lines.append(f"    • {l['type'].replace('_', ' ').title()}")
    else:
        lines.append("  DETECTED LESION FINDINGS: None identified")

    lines.append("")
    lines.append("  CLINICAL REASONING:")

    if clinical_text:
        for para in clinical_text.strip().split("\n"):
            lines.append(f"    {para}")
    else:
        from rag.prompt_templates import RECOMMENDATION_BY_GRADE, FOLLOW_UP_BY_GRADE
        lines.append(f"    {RECOMMENDATION_BY_GRADE.get(grade, '')}")
        lines.append(f"    Follow-up: {FOLLOW_UP_BY_GRADE.get(grade, '')}")

    lines.append("")
    if defer:
        lines.append(f"  ⚠  SPECIALIST DEFERRAL RECOMMENDED")
        lines.append(f"     Reason: {deferral_reason}")
    else:
        lines.append("  ✓  AI confidence sufficient — standard follow-up protocol applies.")

    lines.append("")
    lines.append("  NOTE: This report is AI-generated and must be reviewed by a")
    lines.append("  qualified ophthalmologist. Grounded in AAO/ADA/WHO/ICO guidelines.")
    lines.append("=" * 60)

    return "\n".join(lines)


class DRDifferentialPipeline:
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        aps_coverage: float = 0.9,
        top_k: int = 3,
        use_llm: bool = True,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device
        self.top_k = top_k

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        use_ordinal   = checkpoint.get("use_ordinal", False)
        backbone_type = checkpoint.get("backbone", "resnet18")
        img_size      = checkpoint.get("img_size", 224)
        self.use_ordinal = use_ordinal
        self.temperature = checkpoint.get("temperature", 1.0)

        self.model = HybridDRModel(
            num_classes=5,
            use_ordinal=use_ordinal,
            backbone_type=backbone_type,
            img_size=img_size,
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        # Use the saved feature dim so the checkpoint always loads correctly
        self.lesion_module = LesionAttributionModule(
            in_channels=self.model.cnn_feature_dim
        ).to(device)
        self.lesion_module.load_state_dict(checkpoint["lesion_state"])
        self.lesion_module.eval()

        # Backbone-aware GradCAM hook
        target_layer = _GRADCAM_TARGETS.get(backbone_type, "cnn.feature_extractor")
        self.gradcam = HypothesisGradCAM(self.model, target_layer_name=target_layer)

        self.aps = APSConformalPredictor()
        self.aps.q_hat   = checkpoint.get("aps_q_hat", 0.9)
        self.aps.coverage = aps_coverage

        self.deferral = DeferralMechanism()

        # RAG clinical report generator (Ollama optional; falls back to rule-based)
        self.report_gen = ClinicalReportGenerator(use_llm=use_llm)
        self.preprocess = _make_preprocess(img_size)

    def _load_image(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert("RGB")
        return self.preprocess(img).unsqueeze(0).to(self.device)

    def run(self, image_path: str) -> Dict:
        input_tensor = self._load_image(image_path)

        with torch.no_grad():
            logits, _, _, _ = self.model(input_tensor)
            feature_maps = self.model.get_cnn_feature_maps()
            lesion_maps, lesion_probs = self.lesion_module(feature_maps)

        logits = logits / max(self.temperature, 0.05)

        if self.use_ordinal:
            probs_tensor = ordinal_logits_to_probs(logits).squeeze(0)
        else:
            probs_tensor = torch.softmax(logits, dim=1).squeeze(0)

        probs_np = probs_tensor.detach().cpu().numpy()

        top_k_hypotheses = get_top_k_hypotheses(probs_tensor, k=self.top_k)

        prediction_sets   = self.aps.predict(probs_np[np.newaxis, :])[0]
        defer             = self.deferral.should_defer(prediction_sets)
        deferral_reason   = self.deferral.get_deferral_reason(prediction_sets, probs_np)

        hypothesis_cams = self.gradcam.generate_all_hypothesis_cams(input_tensor, top_k_hypotheses)
        cam_overlays: Dict[int, Image.Image] = {
            grade: self.gradcam.overlay_cam_on_image(input_tensor, cam)
            for grade, cam in hypothesis_cams.items()
        }

        lesion_reports: Dict[int, Dict] = {}
        for grade, _ in top_k_hypotheses:
            lesion_reports[grade] = HypothesisLesionReport.build(
                hypothesis_grade=grade,
                lesion_maps={k: v[0] for k, v in lesion_maps.items()},
                lesion_probs={k: v[0] for k, v in lesion_probs.items()},
            )

        differential = [
            {
                "grade":       grade,
                "probability": round(float(prob), 4),
                "grade_label": DR_GRADE_LABELS[grade],
            }
            for grade, prob in top_k_hypotheses
        ]

        # Claim 5 — RAG-grounded, evidence-cited clinical reports per hypothesis
        clinical_reports = self.report_gen.generate(
            differential, lesion_reports, defer, deferral_reason
        )

        # Primary hypothesis clinical text for the human summary
        primary_grade  = differential[0]["grade"]
        primary_text   = clinical_reports.get(primary_grade, "")
        human_summary  = _format_human_summary(
            differential, lesion_reports, defer, deferral_reason, primary_text
        )

        return {
            "differential":        differential,
            "prediction_set":      prediction_sets,
            "defer_to_specialist": defer,
            "deferral_reason":     deferral_reason,
            "hypothesis_cams":     cam_overlays,
            "lesion_reports":      lesion_reports,
            "clinical_reports":    clinical_reports,   # per-grade LLM/RAG text
            "human_summary":       human_summary,      # formatted human-readable output
        }

    def __del__(self) -> None:
        try:
            self.gradcam.remove_hooks()
        except Exception:
            pass
