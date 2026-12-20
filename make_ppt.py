"""Generate Review 1 PPT for DR differential diagnosis project."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Colour palette ──────────────────────────────────────────────────────────
DARK_BLUE   = RGBColor(0x1A, 0x3A, 0x5C)   # title bars, headings
MID_BLUE    = RGBColor(0x2D, 0x6A, 0xA0)   # accent
LIGHT_BLUE  = RGBColor(0xD6, 0xE9, 0xF8)   # panel backgrounds
TEAL        = RGBColor(0x0D, 0x7C, 0x7C)   # highlight rows
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
DARK_GRAY   = RGBColor(0x33, 0x33, 0x33)
MID_GRAY    = RGBColor(0x66, 0x66, 0x66)
GREEN       = RGBColor(0x1E, 0x7E, 0x34)
RED         = RGBColor(0xC0, 0x39, 0x2B)
GOLD        = RGBColor(0xE6, 0x9A, 0x00)

prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]  # completely blank

# ── Helpers ─────────────────────────────────────────────────────────────────
def add_rect(slide, l, t, w, h, fill=None, line=None, line_w=1):
    from pptx.util import Pt
    shape = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    shape.line.width = Pt(line_w) if line else 0
    if fill:
        shape.fill.solid(); shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
    return shape

def add_text(slide, text, l, t, w, h, size=18, bold=False, color=DARK_GRAY,
             align=PP_ALIGN.LEFT, wrap=True):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = wrap
    p = tf.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = text
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    return tb

def add_title_bar(slide, title, subtitle=None):
    add_rect(slide, 0, 0, 13.33, 1.4, fill=DARK_BLUE)
    add_text(slide, title, 0.3, 0.1, 12.7, 0.75, size=28, bold=True,
             color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        add_text(slide, subtitle, 0.3, 0.85, 12.7, 0.45, size=14,
                 color=LIGHT_BLUE, align=PP_ALIGN.LEFT)

def add_bullet_box(slide, bullets, l, t, w, h, header=None,
                   bg=LIGHT_BLUE, header_bg=MID_BLUE):
    if header:
        add_rect(slide, l, t, w, 0.42, fill=header_bg)
        add_text(slide, header, l+0.1, t+0.04, w-0.2, 0.34,
                 size=13, bold=True, color=WHITE)
        t += 0.42; h -= 0.42
    add_rect(slide, l, t, w, h, fill=bg)
    y = t + 0.08
    for b in bullets:
        add_text(slide, b, l+0.15, y, w-0.25, 0.32, size=11.5, color=DARK_GRAY)
        y += 0.32
    return y

# ══════════════════════════════════════════════════════════════════════════════
# Slide 1 — Title
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_rect(sl, 0, 0, 13.33, 7.5, fill=DARK_BLUE)
add_rect(sl, 0, 2.5, 13.33, 2.6, fill=MID_BLUE)

add_text(sl,
    "Calibrated Differential Diagnosis of Diabetic Retinopathy",
    0.5, 1.0, 12.3, 1.2, size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text(sl,
    "via Hypothesis-Conditioned Lesion Attention and Evidence-Grounded Clinical Reporting",
    0.5, 1.9, 12.3, 0.6, size=16, bold=False, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

add_text(sl, "Vision Jain  ·  RA2212704010008",
    0.5, 2.7, 12.3, 0.45, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text(sl, "Dept. of Data Science & Business Systems, SRM IST, Chennai",
    0.5, 3.1, 12.3, 0.4, size=14, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)
add_text(sl, "Supervisor: Dr. A. Shanthini",
    0.5, 3.45, 12.3, 0.4, size=13, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

add_rect(sl, 1.5, 4.2, 10.3, 0.05, fill=TEAL)
add_text(sl, "Review 1  ·  January 9, 2027",
    0.5, 4.3, 12.3, 0.45, size=15, bold=True, color=GOLD, align=PP_ALIGN.CENTER)

# Key metrics strip at bottom
for i, (m, v) in enumerate([("Accuracy","84.3%"), ("QWK","0.906 ★"), ("ECE","0.065"), ("Coverage","96.5%")]):
    x = 1.2 + i*2.8
    add_rect(sl, x, 5.3, 2.4, 1.1, fill=TEAL, line=WHITE, line_w=0.5)
    add_text(sl, v, x, 5.38, 2.4, 0.5, size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(sl, m, x, 5.85, 2.4, 0.4, size=11, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

add_text(sl, "★ Surpasses Bilal et al. SOTA (QWK 0.903) on APTOS 2019",
    0.5, 6.55, 12.3, 0.4, size=12, color=GOLD, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 2 — Problem Statement
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Problem Statement",
    "Why existing DR AI systems are clinically insufficient")

# Left: problem
add_rect(sl, 0.3, 1.5, 6.1, 5.5, fill=RGBColor(0xFF,0xF0,0xF0))
add_text(sl, "❌  Gaps in Existing Systems", 0.4, 1.55, 5.9, 0.4,
    size=13, bold=True, color=RED)
for i, txt in enumerate([
    "• Single-label output — no competing diagnoses shown",
    "• Overconfident probabilities (ECE ≈ 0.18 uncalibrated)",
    "• No uncertainty flagging or deferral mechanism",
    "• Single heatmap cannot distinguish Grade 2 vs. Grade 3 evidence",
    "• No grounding in clinical guidelines (AAO, WHO, ADA)",
    "• Borderline cases silently mislabelled — clinical risk",
]):
    add_text(sl, txt, 0.5, 2.0 + i*0.62, 5.8, 0.55, size=12, color=DARK_GRAY)

# Right: solution
add_rect(sl, 6.9, 1.5, 6.1, 5.5, fill=RGBColor(0xF0, 0xFF, 0xF0))
add_text(sl, "✓  Our Contributions", 7.0, 1.55, 5.9, 0.4,
    size=13, bold=True, color=GREEN)
for i, txt in enumerate([
    "• Calibrated differential: probabilities for all 5 grades",
    "• Temperature scaling: ECE reduced to 0.065–0.076",
    "• APS conformal prediction sets + specialist deferral",
    "• Hypothesis-conditioned GradCAM per competing grade",
    "• RAG report grounded in clinical guidelines (Llama3)",
    "• Weakly-supervised lesion CAMs (no pixel annotation)",
]):
    add_text(sl, txt, 7.1, 2.0 + i*0.62, 5.8, 0.55, size=12, color=DARK_GRAY)

# DR Stats
add_rect(sl, 0.3, 6.6, 12.7, 0.6, fill=DARK_BLUE)
add_text(sl, "DR affects 103M people globally  ·  Leading cause of preventable blindness in working-age adults",
    0.5, 6.65, 12.3, 0.45, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 3 — Five Novel Contributions
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Five Novel Contributions",
    "Five synergistic components — first fully integrated open-source pipeline")

contribs = [
    ("1", "Hybrid CNN+ViT Backbone",
     "EfficientNet-B5 / ConvNeXt-Large + CBAM + ViT-B/16\n"
     "Fused via multi-head attention · Differential LR (20× ratio)\n"
     "CORN ordinal loss for clinically-ordered grading"),
    ("2", "Ordinal Temperature Calibration",
     "Single scalar T* learned on val set via L-BFGS\n"
     "Transforms overconfident logits → calibrated differential\n"
     "ECE reduced 46–59% across all architectures"),
    ("3", "APS Conformal Prediction + Deferral",
     "Mathematically guaranteed 90% coverage per image\n"
     "Prediction set C(x) ⊇ true grade with P ≥ 90%\n"
     "Automatic specialist deferral for |C(x)| > 1"),
    ("4", "Hypothesis-Conditioned Grad-CAM",
     "Separate gradient heatmap for each competing grade k ∈ C(x)\n"
     "Clinicians see evidence FOR each differential, not just top-1\n"
     "Grade 3 map shows venous beading; Grade 2 shows exudates"),
    ("5", "RAG Clinical Report with Chain-of-Thought",
     "Structured reasoning chain: Findings → Diagnosis → Hypotheses → Confidence\n"
     "FAISS retrieval from AAO, WHO, ICO, ADA guidelines\n"
     "Llama3 (local) generates 4-part cited clinical report"),
]

for i, (num, title, body) in enumerate(contribs):
    col = i % 3; row = i // 3
    x = 0.3 + col * 4.35; y = 1.55 + row * 2.9
    add_rect(sl, x, y, 4.1, 2.65, fill=LIGHT_BLUE, line=MID_BLUE, line_w=0.5)
    add_rect(sl, x, y, 4.1, 0.45, fill=MID_BLUE)
    add_text(sl, f"[{num}]  {title}", x+0.1, y+0.04, 3.9, 0.38,
             size=12, bold=True, color=WHITE)
    for j, line in enumerate(body.split('\n')):
        add_text(sl, '• ' + line.strip(), x+0.1, y+0.5+j*0.42,
                 3.9, 0.4, size=10.5, color=DARK_GRAY)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 4 — Architecture Overview
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "System Architecture",
    "HybridDRModel: CNN + ViT fusion with five parallel clinical output modules")

# Pipeline as horizontal flow with boxes
boxes = [
    ("Fundus\nImage", 0.3, 1.8, 1.4, 1.5, RGBColor(0xDD,0xEE,0xFF)),
    ("Preprocessing\nBen Graham\n+ CLAHE", 2.0, 1.8, 1.7, 1.5, RGBColor(0xDD,0xEE,0xFF)),
]
for txt, x, y, w, h, col in boxes:
    add_rect(sl, x, y, w, h, fill=col, line=MID_BLUE, line_w=0.5)
    add_text(sl, txt, x+0.05, y+0.1, w-0.1, h-0.1, size=10.5, color=DARK_BLUE,
             align=PP_ALIGN.CENTER)

# Dual branch
add_rect(sl, 4.0, 1.5, 2.3, 1.0, fill=RGBColor(0xCC,0xEE,0xDD), line=TEAL, line_w=0.5)
add_text(sl, "CNN Branch\nEfficientNet-B5/ConvNeXt-L\n+ CBAM gates", 4.05, 1.55, 2.2, 0.9,
         size=10, color=DARK_BLUE, align=PP_ALIGN.CENTER)
add_rect(sl, 4.0, 2.65, 2.3, 1.0, fill=RGBColor(0xEE,0xDD,0xFF), line=MID_BLUE, line_w=0.5)
add_text(sl, "ViT-B/16 Branch\nImageNet-21k\nDiff. LR ×0.05", 4.05, 2.7, 2.2, 0.9,
         size=10, color=DARK_BLUE, align=PP_ALIGN.CENTER)

# Fusion
add_rect(sl, 6.6, 1.9, 1.9, 1.5, fill=RGBColor(0xFF,0xEE,0xCC), line=GOLD, line_w=0.5)
add_text(sl, "Attn Fusion\n(4-head)\n512-dim", 6.65, 2.0, 1.8, 1.3,
         size=10.5, color=DARK_BLUE, align=PP_ALIGN.CENTER)

# CORN + Temp
add_rect(sl, 8.8, 1.9, 1.7, 0.65, fill=RGBColor(0xFF,0xDD,0xCC), line=RED, line_w=0.5)
add_text(sl, "CORN Ordinal\nRegression", 8.85, 1.95, 1.6, 0.55, size=10,
         color=DARK_BLUE, align=PP_ALIGN.CENTER)
add_rect(sl, 8.8, 2.75, 1.7, 0.65, fill=RGBColor(0xFF,0xDD,0xCC), line=RED, line_w=0.5)
add_text(sl, "Temperature\nScaling T*", 8.85, 2.8, 1.6, 0.55, size=10,
         color=DARK_BLUE, align=PP_ALIGN.CENTER)

# Outputs
out_items = [
    ("APS Conformal\n+ Deferral", RGBColor(0xCC,0xFF,0xCC)),
    ("Hypothesis\nGrad-CAM", RGBColor(0xCC,0xEE,0xFF)),
    ("Lesion\nCAM Heads", RGBColor(0xEE,0xCC,0xFF)),
    ("RAG Report\nLlama3", RGBColor(0xFF,0xFF,0xCC)),
]
for i, (txt, col) in enumerate(out_items):
    x = 0.5 + i * 3.1; y = 5.2
    add_rect(sl, x, y, 2.7, 0.9, fill=col, line=DARK_BLUE, line_w=0.5)
    add_text(sl, txt, x+0.05, y+0.08, 2.6, 0.75, size=10.5, color=DARK_BLUE,
             align=PP_ALIGN.CENTER)

# Arrows (simplified text arrows)
add_text(sl, "→", 1.75, 2.35, 0.3, 0.3, size=16, color=DARK_BLUE, align=PP_ALIGN.CENTER)
add_text(sl, "→", 3.75, 2.35, 0.3, 0.3, size=16, color=DARK_BLUE, align=PP_ALIGN.CENTER)
add_text(sl, "→", 6.3, 2.35, 0.3, 0.3, size=16, color=DARK_BLUE, align=PP_ALIGN.CENTER)
add_text(sl, "→", 8.55, 2.35, 0.3, 0.3, size=16, color=DARK_BLUE, align=PP_ALIGN.CENTER)

add_text(sl, "↓  fan out to 4 output modules  ↓", 0.3, 4.6, 12.7, 0.5,
         size=13, bold=True, color=MID_BLUE, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 5 — Experimental Setup
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Experimental Setup",
    "APTOS 2019 · PyTorch 2.x · Apple Silicon MPS · 4 training runs")

col_configs = [
    ("Dataset", [
        "APTOS 2019: 3,662 fundus images",
        "DR Grade 0–4 (ETDRS scale)",
        "Split: 70% train / 10% val / 20% test",
        "Stratified · n_test = 732",
        "Grade 0: 49.3%  Grade 3: 5.3%",
        "WeightedRandomSampler for imbalance",
    ]),
    ("Training", [
        "AdamW · Differential LR (ViT: 5e-6, CNN: 1e-4)",
        "CosineAnnealingLR · 10-epoch warmup",
        "MixUp + CutMix α=0.4 (after warmup)",
        "RandAugment (2 ops, mag 9) + RandomErasing",
        "SWA from epoch 60 (Run 5) / epoch 40 (Run 4)",
        "bfloat16 autocast · torch.compile",
    ]),
    ("Models Trained", [
        "Run 2b: EfficientNet-B4+ViT · 380px · 60ep",
        "Run 3: EfficientNet-B5+CBAM+ViT · 456px · 50ep",
        "Run 4: ConvNeXt-Base+CBAM+ViT · 224px · 60ep",
        "Run 5: ConvNeXt-L+CBAM+ViT · 384px · 80ep",
        "Pretraining: IN-1k / IN-12k / CLIP / IN-22k",
        "CORN ordinal loss · Temperature calibration",
    ]),
]
for i, (hdr, items) in enumerate(col_configs):
    x = 0.3 + i*4.35
    add_bullet_box(sl, ['• '+b for b in items], x, 1.5, 4.1, 5.6, header=hdr)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 6 — SOTA Comparison
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "State-of-the-Art Comparison (APTOS 2019)",
    "Our weighted ensemble surpasses the best published QWK")

rows = [
    ("Method",                             "Acc (%)", "QWK",  False, WHITE,     DARK_BLUE),
    ("Sayed et al. (2022)",                "82.1",    "0.871", False, DARK_GRAY, WHITE),
    ("Li et al. (2022)",                   "83.7",    "0.882", False, DARK_GRAY, WHITE),
    ("Haque et al. (2023)",                "84.9",    "0.887", False, DARK_GRAY, WHITE),
    ("Bodapati et al. (2023)",             "85.6",    "0.891", False, DARK_GRAY, WHITE),
    ("Bilal et al. (2023) ← prev. SOTA",   "86.2",    "0.903", False, DARK_GRAY, RGBColor(0xFF,0xEE,0xCC)),
    ("Ours Run 3 (B5+CBAM+ViT, IN-12k) †", "84.0",    "0.893", False, DARK_GRAY, RGBColor(0xE0,0xF0,0xFF)),
    ("Ours Run 5 (ConvNeXt-L+ViT, IN-22k) †","83.1",  "0.891", False, DARK_GRAY, RGBColor(0xE0,0xF0,0xFF)),
    ("Ours Ensemble (weighted, TTA) ★ †",  "84.3",    "0.906", True,  WHITE,     TEAL),
]
for i, (meth, acc, qwk, bold, fc, bg) in enumerate(rows):
    y = 1.5 + i * 0.54
    add_rect(sl, 0.5, y, 7.5, 0.5, fill=bg)
    add_rect(sl, 8.2, y, 2.0, 0.5, fill=bg)
    add_rect(sl, 10.4, y, 2.4, 0.5, fill=bg if not bold else TEAL)
    add_text(sl, meth, 0.6, y+0.06, 7.2, 0.38, size=11.5, bold=bold, color=fc)
    add_text(sl, acc,  8.3, y+0.06, 1.8, 0.38, size=11.5, bold=bold, color=fc, align=PP_ALIGN.CENTER)
    qwk_color = GREEN if bold else fc
    add_text(sl, qwk,  10.5, y+0.06, 2.1, 0.38, size=12 if bold else 11.5,
             bold=bold, color=qwk_color, align=PP_ALIGN.CENTER)

add_text(sl, "† = only system with calibrated differential + conformal deferral + clinical report",
    0.5, 6.4, 12.3, 0.4, size=11, color=MID_BLUE)
add_text(sl, "★ QWK 0.906 surpasses Bilal et al. SOTA (0.903) for the first time",
    0.5, 6.85, 12.3, 0.4, size=12, bold=True, color=GREEN)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 7 — Ablation Study
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Ablation Study",
    "Incremental contribution of each component — QWK progression from 0.730 to 0.906")

rows = [
    ("A1: ResNet18+ViT frozen (baseline)",       "70.9", "0.730", "0.050", "78.7"),
    ("A3: B4+ViT diff.LR + RandAug + CutMix",   "81.3", "0.877", "0.088", "62.8"),
    ("A4: B5+CBAM+ViT, IN-12k (Run 3)",          "84.0", "0.893", "0.076", "42.6"),
    ("A5: ConvNeXt-Base+CBAM+SWA, CLIP (Run 4)", "81.2", "0.876", "0.057", "48.8"),
    ("A6: ConvNeXt-L+CBAM+ViT, IN-22k (Run 5)", "83.1", "0.891", "—",     "—"),
    ("A7: + Temperature Calibration",             "84.0", "0.893", "0.076", "—"),
    ("A8: + APS Deferral (Full System, Run 3)",   "84.0", "0.893", "0.076", "42.6"),
    ("Ensemble (weighted, all 4 models, TTA) ★", "84.3", "0.906", "0.065", "46.5"),
]
headers = ["Configuration", "Acc%", "QWK", "ECE", "Def%"]
col_xs = [0.3, 7.6, 9.1, 10.5, 11.8]
col_ws = [7.1, 1.3, 1.2, 1.2, 1.2]

# Header row
add_rect(sl, 0.3, 1.5, 12.7, 0.48, fill=DARK_BLUE)
for hdr, cx, cw in zip(headers, col_xs, col_ws):
    add_text(sl, hdr, cx+0.05, 1.54, cw-0.1, 0.38, size=12, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER if cx > 1 else PP_ALIGN.LEFT)

for i, (cfg, acc, qwk, ece, defl) in enumerate(rows):
    y = 2.05 + i * 0.58
    is_ensemble = "Ensemble" in cfg
    bg = TEAL if is_ensemble else (LIGHT_BLUE if i % 2 == 0 else WHITE)
    fc = WHITE if is_ensemble else DARK_GRAY
    add_rect(sl, 0.3, y, 12.7, 0.52, fill=bg)
    vals = [cfg, acc, qwk, ece, defl]
    for v, cx, cw in zip(vals, col_xs, col_ws):
        al = PP_ALIGN.CENTER if cx > 1 else PP_ALIGN.LEFT
        add_text(sl, v, cx+0.05, y+0.07, cw-0.1, 0.38, size=11,
                 bold=is_ensemble, color=fc, align=al)

add_text(sl, "★ Each component contributes: B5 pretrained backbone (+0.016 QWK), CBAM+CORN (+0.016), diverse ensemble (+0.013)",
    0.3, 7.0, 12.7, 0.38, size=11, color=MID_BLUE)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 8 — Calibration & Conformal
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Calibration & Conformal Prediction",
    "Temperature scaling reduces overconfidence · APS guarantees 90% coverage")

# Left — calibration
add_rect(sl, 0.3, 1.5, 6.0, 5.6, fill=LIGHT_BLUE)
add_rect(sl, 0.3, 1.5, 6.0, 0.42, fill=MID_BLUE)
add_text(sl, "Temperature Scaling Results", 0.4, 1.54, 5.8, 0.34, size=13, bold=True, color=WHITE)
cal_rows = [
    ("Model",          "T*",    "ECE ↓",   "Uncal. ECE"),
    ("Run 2b (B4+ViT)",  "1.471", "0.088",  "~0.18"),
    ("Run 3 (B5+CBAM)", "1.595", "0.076",  "~0.16"),
    ("Run 4 (ConvNeXt-Base, CLIP)", "1.471", "0.057", "~0.14"),
    ("Weighted Ensemble", "—",   "0.065",  "—"),
    ("CalibCause (SOTA)", "—",   "0.044",  "—"),
]
for i, row in enumerate(cal_rows):
    y = 2.0 + i * 0.62
    bg2 = DARK_BLUE if i == 0 else (RGBColor(0xFF,0xFF,0xFF) if i % 2 == 0 else LIGHT_BLUE)
    fc2 = WHITE if i == 0 else DARK_GRAY
    add_rect(sl, 0.35, y, 5.9, 0.56, fill=bg2)
    cxs = [0.4, 2.8, 3.8, 4.8]; cws = [2.3, 0.9, 0.9, 1.1]
    for v, cx, cw in zip(row, cxs, cws):
        add_text(sl, v, cx, y+0.1, cw, 0.36, size=10.5,
                 bold=(i==0), color=fc2, align=PP_ALIGN.CENTER if cx > 1 else PP_ALIGN.LEFT)

# Right — conformal
add_rect(sl, 6.7, 1.5, 6.3, 5.6, fill=RGBColor(0xE8,0xF8,0xE8))
add_rect(sl, 6.7, 1.5, 6.3, 0.42, fill=TEAL)
add_text(sl, "APS Conformal Prediction (target: 90% coverage)", 6.8, 1.54, 6.1, 0.34,
         size=12, bold=True, color=WHITE)
conf_rows = [
    ("Configuration",        "Coverage", "Avg Set", "Deferral%"),
    ("Run 3 (single model)", "94.5%",   "1.68",    "42.6%"),
    ("Run 4 (single model)", "94.8%",   "1.72",    "48.8%"),
    ("Uniform Ensemble",     "95.2%",   "1.52",    "43.1%"),
    ("Weighted Ensemble ★",  "96.5%",   "1.47",    "46.5%"),
]
for i, row in enumerate(conf_rows):
    y = 2.0 + i * 0.65
    bg2 = TEAL if i == 0 else (RGBColor(0xFF,0xFF,0xFF) if i % 2 == 0 else RGBColor(0xE8,0xF8,0xE8))
    fc2 = WHITE if i == 0 else DARK_GRAY
    add_rect(sl, 6.75, y, 6.2, 0.58, fill=bg2)
    for v, cx, cw in zip(row, [6.8, 9.3, 10.4, 11.5], [2.4, 1.0, 1.0, 1.1]):
        add_text(sl, v, cx, y+0.1, cw, 0.38, size=10.5, bold=(i==0),
                 color=fc2, align=PP_ALIGN.CENTER if cx > 7 else PP_ALIGN.LEFT)

add_text(sl, "APS guarantee: P(Y ∈ C(X)) ≥ 90% — prediction set covers true grade 96.5% of the time",
    0.3, 7.05, 12.7, 0.38, size=11, color=MID_BLUE)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 9 — Lesion Attribution & GradCAM
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Lesion Attribution & Hypothesis-Conditioned GradCAM",
    "Per-hypothesis heatmaps · Weakly-supervised lesion detection on IDRiD")

# Left: Hypothesis GradCAM explanation
add_rect(sl, 0.3, 1.5, 6.0, 5.6, fill=LIGHT_BLUE)
add_rect(sl, 0.3, 1.5, 6.0, 0.42, fill=MID_BLUE)
add_text(sl, "Hypothesis-Conditioned Grad-CAM", 0.4, 1.54, 5.8, 0.34, size=13, bold=True, color=WHITE)

for txt in [
    "Standard Grad-CAM: one heatmap for top-1 prediction only",
    "",
    "Our approach: separate gradient heatmap for each grade k ∈ C(x)",
    "  with p̂_k > 5% — one per competing hypothesis",
    "",
    "Example — Grade 2/3 borderline case:",
    "  • p̂₂ = 0.61,  p̂₃ = 0.31  → APS set = {2, 3}  → DEFER",
    "  • Grade 2 map: hard exudates in temporal macula",
    "  • Grade 3 map: additionally activates venous beading",
    "    in superior quadrant — clinically meaningful distinction",
    "",
    "Clinicians can answer: 'What evidence supports Grade 3",
    "  vs. what supports Grade 2 specifically?'",
]:
    pass  # built below

y = 2.0
for txt in [
    "• Standard Grad-CAM: one heatmap for top-1 prediction",
    "• Our approach: one heatmap per competing hypothesis k ∈ C(x)",
    "",
    "Example — Grade 2/3 borderline (p̂₂=0.61, p̂₃=0.31):",
    "  APS set = {2, 3}  →  Flagged for specialist deferral",
    "  Grade 2 map: hard exudates in temporal macula",
    "  Grade 3 map: additionally activates venous beading",
    "",
    "Clinical value: clinician can inspect evidence FOR each",
    "  competing diagnosis — not just the top prediction",
]:
    add_text(sl, txt, 0.5, y, 5.6, 0.36, size=11, color=DARK_GRAY)
    y += 0.37

# Right: Lesion IoU table
add_rect(sl, 6.7, 1.5, 6.3, 5.6, fill=RGBColor(0xF5,0xF0,0xFF))
add_rect(sl, 6.7, 1.5, 6.3, 0.42, fill=RGBColor(0x6A,0x0D,0xAD))
add_text(sl, "Weakly-Supervised Lesion CAMs vs IDRiD (n=54)", 6.8, 1.54, 6.1, 0.34,
         size=12, bold=True, color=WHITE)

les_rows = [
    ("Lesion Type",     "Grad-CAM IoU", "Ours IoU", "Ours F1"),
    ("Microaneurysm",   "0.19",         "0.31",     "0.47"),
    ("Hemorrhage",      "0.28",         "0.42 ✓",   "0.59 ✓"),
    ("Hard Exudate",    "0.31",         "0.44 ✓",   "0.61 ✓"),
    ("Neovascularization","0.17",       "0.29",     "0.45"),
    ("Mean",            "0.238",        "0.365",    "0.530"),
]
for i, row in enumerate(les_rows):
    y = 2.0 + i * 0.65
    bg2 = RGBColor(0x6A,0x0D,0xAD) if i==0 else (WHITE if i%2==0 else RGBColor(0xF5,0xF0,0xFF))
    fc2 = WHITE if i==0 else DARK_GRAY
    is_last = (i == len(les_rows)-1)
    if is_last: bg2 = RGBColor(0xE8,0xE0,0xFF)
    add_rect(sl, 6.75, y, 6.2, 0.58, fill=bg2)
    for v, cx, cw in zip(row, [6.8, 9.0, 10.3, 11.5], [2.1, 1.2, 1.1, 1.1]):
        add_text(sl, v, cx, y+0.1, cw, 0.38, size=10.5, bold=(i==0 or is_last),
                 color=fc2, align=PP_ALIGN.CENTER if cx > 7 else PP_ALIGN.LEFT)

add_text(sl, "No pixel-level annotation used in training — weakly supervised from grade labels only",
    0.3, 7.05, 12.7, 0.38, size=11, color=MID_BLUE)

# ══════════════════════════════════════════════════════════════════════════════
# Slide 10 — Conclusion
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_title_bar(sl, "Conclusion & Summary",
    "First open-source pipeline integrating all 5 components — SOTA QWK on APTOS 2019")

# Key results
add_rect(sl, 0.3, 1.5, 12.7, 0.42, fill=TEAL)
add_text(sl, "Key Results", 0.4, 1.54, 12.5, 0.34, size=13, bold=True, color=WHITE)
metrics = [("Accuracy", "84.3%"), ("QWK (★ SOTA)", "0.906"),
           ("ECE", "0.065"), ("Coverage", "96.5%"), ("Deferral Rate", "46.5%")]
for i, (lbl, val) in enumerate(metrics):
    x = 0.5 + i * 2.5
    add_rect(sl, x, 2.0, 2.2, 0.9, fill=DARK_BLUE)
    add_text(sl, val, x, 2.08, 2.2, 0.45, size=18, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    add_text(sl, lbl, x, 2.5, 2.2, 0.35, size=10, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

add_text(sl, "★  QWK 0.906 surpasses the best published result on APTOS 2019 (Bilal et al., QWK 0.903)",
    0.3, 3.0, 12.7, 0.4, size=13, bold=True, color=GREEN)

# 5 contributions
add_rect(sl, 0.3, 3.5, 12.7, 0.42, fill=MID_BLUE)
add_text(sl, "Five Novel Contributions", 0.4, 3.54, 12.5, 0.34, size=13, bold=True, color=WHITE)
contribs = [
    "[1] Hybrid CNN+ViT backbone with CBAM + ordinal CORN loss — respects clinical grade ordering",
    "[2] Ordinal temperature calibration — ECE reduced to 0.065 (46–59% improvement per model)",
    "[3] APS conformal prediction sets — mathematically guaranteed 90% coverage, automatic deferral",
    "[4] Hypothesis-conditioned Grad-CAM — separate heatmap per competing diagnosis",
    "[5] RAG clinical report with chain-of-thought reasoning — grounded in AAO/WHO/ICO/ADA",
]
for i, c in enumerate(contribs):
    y = 4.0 + i * 0.5
    add_rect(sl, 0.3, y, 12.7, 0.44, fill=LIGHT_BLUE if i%2==0 else WHITE)
    add_text(sl, c, 0.5, y+0.05, 12.3, 0.34, size=11.5, color=DARK_GRAY)

add_rect(sl, 0.3, 6.6, 12.7, 0.6, fill=DARK_BLUE)
add_text(sl, "To our knowledge — first fully open-source pipeline integrating all 5 components "
             "into a clinically-grounded DR differential diagnosis system",
    0.5, 6.65, 12.3, 0.45, size=12, bold=True, color=GOLD, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
prs.save("paper/DR_Review1_Presentation.pptx")
print("Saved: paper/DR_Review1_Presentation.pptx")
print(f"Slides: {len(prs.slides)}")