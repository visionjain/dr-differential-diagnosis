from __future__ import annotations

from typing import Dict, List, Optional

from .retriever import ClinicalGuidelinesRetriever


DR_GRADE_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

LESION_MEANINGS = {
    "microaneurysm": "small dot-like red lesions indicating capillary wall weakness — earliest sign of DR",
    "hemorrhage": "flame or dot hemorrhages indicating retinal blood vessel rupture",
    "hard_exudate": "bright yellow deposits from leaking plasma — sign of macular involvement risk",
    "neovascularization": "new blood vessel growth indicating advanced proliferative stage",
}

GRADE_CONCERN = {
    0: "No diabetic changes are visible. Continue routine screening.",
    1: "Early changes present. The eye is at risk of progression; glycaemic control is critical.",
    2: "Moderate damage has occurred. Close monitoring and ophthalmology referral are recommended.",
    3: "Severe damage with high risk of progression to sight-threatening PDR. Urgent referral needed.",
    4: "Proliferative stage — new vessels risk bleeding and retinal detachment. Emergency ophthalmology required.",
}


def _build_query(grade: int, present_lesions: List[str], confidence: float) -> str:
    lesion_str = ", ".join(l.replace("_", " ") for l in present_lesions) if present_lesions else "unspecified lesions"
    return (
        f"Diabetic retinopathy grade {grade} ({DR_GRADE_LABELS[grade]}) "
        f"with {lesion_str}. Confidence {confidence:.0%}. "
        f"Management, referral criteria, and follow-up."
    )


def _build_reasoning_chain(
    grade: int,
    grade_label: str,
    confidence: float,
    present_lesions: List[str],
    pred_set: Optional[List[int]] = None,
    all_probs: Optional[Dict[int, float]] = None,
) -> str:
    """Build a human-readable reasoning chain explaining the AI's decision."""
    lines = []

    # Step 1: What was found
    if present_lesions:
        lesion_descriptions = []
        for l in present_lesions:
            meaning = LESION_MEANINGS.get(l, l.replace("_", " "))
            lesion_descriptions.append(f"{l.replace('_', ' ')} ({meaning})")
        lines.append(f"VISUAL FINDINGS: The model detected {'; '.join(lesion_descriptions)}.")
    else:
        lines.append("VISUAL FINDINGS: No specific lesion biomarkers were activated above threshold.")

    # Step 2: Why this grade
    lines.append(
        f"DIAGNOSIS REASONING: Based on these findings, the model assigns Grade {grade} "
        f"({grade_label}) with {confidence:.1%} probability. {GRADE_CONCERN[grade]}"
    )

    # Step 3: Alternative hypotheses (if prediction set has multiple)
    if pred_set and len(pred_set) > 1 and all_probs:
        alts = [f"Grade {g} ({DR_GRADE_LABELS[g]}, {all_probs.get(g, 0):.1%})" for g in pred_set if g != grade]
        if alts:
            lines.append(
                f"COMPETING HYPOTHESES: The conformal predictor also includes {', '.join(alts)} "
                f"in the 90% coverage set. The boundary between these grades is clinically significant "
                f"and warrants specialist confirmation."
            )

    # Step 4: Confidence interpretation
    if confidence >= 0.80:
        conf_interp = "HIGH confidence — the model is reliable for this prediction."
    elif confidence >= 0.55:
        conf_interp = "MODERATE confidence — clinical review is recommended."
    else:
        conf_interp = "LOW confidence — specialist review is essential; do not act on AI alone."
    lines.append(f"CONFIDENCE INTERPRETATION: {conf_interp}")

    return "\n".join(lines)


def _format_report_with_ollama(
    grade: int,
    grade_label: str,
    confidence: float,
    present_lesions: List[str],
    retrieved_passages: List[dict],
    defer: bool,
    deferral_reason: str,
    reasoning_chain: str = "",
) -> str:
    try:
        import ollama

        context = "\n\n".join(
            f"[{p['source']}]: {p['text']}" for p in retrieved_passages
        )
        lesion_str = ", ".join(l.replace("_", " ") for l in present_lesions) if present_lesions else "none identified"

        prompt = f"""You are a clinical AI assistant. Your job is to explain what the AI model found in a fundus photograph and what the patient or referring doctor should do next. Use plain, clear language that a non-specialist doctor can read.

AI Model Findings:
{reasoning_chain}

Detected lesions: {lesion_str}
Specialist deferral: {"YES — " + deferral_reason if defer else "No"}

Clinical Guideline Evidence (cite these using [SOURCE]):
{context}

Write a 4-part structured report:

1. WHAT WAS FOUND: Describe what biomarkers the AI detected and what they indicate clinically.
2. DIAGNOSIS: State the most likely DR grade and severity, with confidence.
3. CLINICAL CONCERN: Explain in plain language why this finding matters for the patient's eye health.
4. RECOMMENDED ACTION: State clearly what the doctor/patient should do (follow-up interval, referral urgency, lifestyle). Cite guidelines.

Keep each section to 1-2 sentences. Use plain English, not jargon.
"""
        response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"].strip()

    except Exception:
        return _format_report_fallback(
            grade, grade_label, confidence, present_lesions, retrieved_passages,
            defer, deferral_reason, reasoning_chain
        )


def _format_report_fallback(
    grade: int,
    grade_label: str,
    confidence: float,
    present_lesions: List[str],
    retrieved_passages: List[dict],
    defer: bool,
    deferral_reason: str,
    reasoning_chain: str = "",
) -> str:
    lesion_str = ", ".join(l.replace("_", " ") for l in present_lesions) if present_lesions else "none identified"
    source = retrieved_passages[0]["source"] if retrieved_passages else "GUIDELINES"
    passage = retrieved_passages[0]["text"][:300] if retrieved_passages else ""

    report_parts = []

    # WHAT WAS FOUND
    if present_lesions:
        descriptions = [f"{l.replace('_', ' ')} ({LESION_MEANINGS.get(l, '')})" for l in present_lesions]
        report_parts.append(
            f"WHAT WAS FOUND: The AI detected {'; '.join(descriptions)} in the fundus image."
        )
    else:
        report_parts.append("WHAT WAS FOUND: No specific DR biomarkers were detected above clinical threshold.")

    # DIAGNOSIS
    report_parts.append(
        f"DIAGNOSIS: Grade {grade} — {grade_label} (confidence {confidence:.1%})."
    )

    # CLINICAL CONCERN
    report_parts.append(f"CLINICAL CONCERN: {GRADE_CONCERN[grade]}")

    # RECOMMENDED ACTION
    report_parts.append(f"RECOMMENDED ACTION: Per [{source}]: {passage[:200]}...")

    if defer:
        report_parts.append(f"NOTE: {deferral_reason}")

    return "\n\n".join(report_parts)


class ClinicalReportGenerator:
    def __init__(self, use_llm: bool = True) -> None:
        self.retriever = ClinicalGuidelinesRetriever()
        self.use_llm = use_llm

    def generate(
        self,
        differential: List[Dict],
        lesion_reports: Dict[int, Dict],
        defer: bool,
        deferral_reason: str,
        pred_set: Optional[List[int]] = None,
        all_probs: Optional[Dict[int, float]] = None,
    ) -> Dict[int, str]:
        reports: Dict[int, str] = {}

        for entry in differential:
            grade = entry["grade"]
            confidence = entry["probability"]
            grade_label = entry["grade_label"]

            lesion_report = lesion_reports.get(grade, {})
            present_lesions = [
                l["type"]
                for l in lesion_report.get("supporting_lesions", [])
                if l["present"]
            ]

            query = _build_query(grade, present_lesions, confidence)
            passages = self.retriever.retrieve(query, top_k=4)

            # Build natural-language reasoning chain
            reasoning = _build_reasoning_chain(
                grade, grade_label, confidence, present_lesions, pred_set, all_probs
            )

            if self.use_llm:
                text = _format_report_with_ollama(
                    grade, grade_label, confidence, present_lesions,
                    passages, defer, deferral_reason, reasoning
                )
            else:
                text = _format_report_fallback(
                    grade, grade_label, confidence, present_lesions,
                    passages, defer, deferral_reason, reasoning
                )

            reports[grade] = text

        return reports

