from __future__ import annotations

SYSTEM_PROMPT = """You are a clinical AI assistant specializing in diabetic retinopathy (DR) diagnosis support.
Your role is to generate structured, evidence-grounded clinical reports for ophthalmologists and primary care physicians.

STRICT RULES:
1. Every clinical recommendation MUST be followed by a source citation in the format: [Source: GUIDELINE_NAME §SECTION — "exact quote"]
2. Do NOT invent facts, statistics, or recommendations not present in the provided guideline context.
3. Use clear, professional clinical language appropriate for a referring physician.
4. Acknowledge model uncertainty explicitly when deferral is recommended.
5. Structure your response as valid JSON matching the specified output schema.
6. Never state a grade probability as an absolute certainty — always use language like "consistent with", "suggestive of", "most likely".

OUTPUT FORMAT: Respond with a single JSON object with keys:
{
  "lesion_summary": "Plain English summary of detected lesions",
  "primary_recommendation": "Main clinical action",
  "follow_up_interval": "e.g. Every 6 months",
  "deferral_reason": "Explanation if specialist referral recommended, else null",
  "citations": ["Source: X §Y — 'quote'", ...],
  "full_text": "Complete formatted clinical report as a single string"
}
"""

REPORT_PROMPT_TEMPLATE = """Generate a clinical DR diagnostic report based on the following AI model outputs and clinical guideline context.

=== AI MODEL DIFFERENTIAL DIAGNOSIS ===
{differential_section}

=== DETECTED LESION FINDINGS ===
{lesion_section}

=== RELEVANT CLINICAL GUIDELINE EXCERPTS ===
{guidelines_section}

=== DEFERRAL STATUS ===
{deferral_section}

Based on the above, generate a structured clinical report. For each recommendation, cite the specific guideline excerpt provided. Do not use any knowledge outside the provided guideline excerpts for clinical recommendations.
"""

DIFFERENTIAL_SECTION_TEMPLATE = """Hypothesis {rank}: Grade {grade} — {grade_label}
  Calibrated Probability: {probability:.1%}
  Prediction Set Membership: {in_set}
  Supporting Lesions: {lesion_list}
"""

CITATION_FORMAT = "Per [{source}]: \"{quote}\""

GRADE_LABELS = {
    0: "No Diabetic Retinopathy",
    1: "Mild Non-Proliferative DR",
    2: "Moderate Non-Proliferative DR",
    3: "Severe Non-Proliferative DR",
    4: "Proliferative DR",
}

FOLLOW_UP_BY_GRADE = {
    0: "Annual screening",
    1: "Annual examination",
    2: "Every 6–12 months; immediate referral if macular edema present",
    3: "Every 3–4 months; urgent ophthalmology referral within 2–4 weeks",
    4: "Immediate ophthalmology referral; treatment within 1–2 weeks",
}

RECOMMENDATION_BY_GRADE = {
    0: "No ocular intervention required. Optimize systemic glycemic control, blood pressure, and lipid management.",
    1: "Optimize systemic control. Annual ophthalmic follow-up. Patient education on DR warning symptoms.",
    2: "Ophthalmology referral for comprehensive examination and OCT assessment. Evaluate for clinically significant macular edema.",
    3: "Urgent ophthalmology referral. Consider early panretinal photocoagulation in high-risk patients. Treat any center-involving macular edema.",
    4: "Immediate referral to vitreoretinal surgeon. High-risk PDR requires panretinal photocoagulation or anti-VEGF within 2 weeks.",
}
