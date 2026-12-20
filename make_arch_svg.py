"""Generate a Lucidchart-style architecture diagram as SVG → PDF/PNG."""
import textwrap, cairosvg

W, H = 1600, 820

# ── Colour palette ─────────────────────────────────────────────────────────
BG       = "#F8F9FB"
GRID     = "#E8ECF2"

C_INPUT  = "#2C3E50"      # dark slate
C_CNN    = "#1A5276"      # deep blue
C_VIT    = "#1D6A45"      # deep green
C_FUSION = "#0E6B6B"      # teal
C_CORN   = "#7D3C0A"      # deep amber
C_TEMP   = "#6B1414"      # deep red
C_OUT1   = "#145A32"      # grade output – dark green
C_OUT2   = "#4A235A"      # APS – purple
C_OUT3   = "#7E5109"      # GradCAM – amber
C_OUT4   = "#1B2631"      # RAG – near-black
C_GRP    = "#E8F0F8"      # group background
C_GRP2   = "#EBF5EB"      # ViT group background
SHADOW   = "rgba(0,0,0,0.18)"

FONT = "Arial, Helvetica, sans-serif"
MONO = "'Courier New', Courier, monospace"

def esc(t): return t.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

# ── SVG builder helpers ─────────────────────────────────────────────────────
parts = []

def raw(s): parts.append(s)

def rect(x, y, w, h, rx=12, fill="#fff", stroke="#ccc", sw=1.5,
         opacity=1.0, dash=""):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
        f'opacity="{opacity}" {d}/>')

def shadow_rect(x, y, w, h, rx=12, fill="#fff", stroke="#bbb", sw=1.5):
    # drop shadow layer
    raw(f'<rect x="{x+4}" y="{y+4}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" '
        f'fill="rgba(0,0,0,0.13)" filter="url(#blur)"/>')
    rect(x, y, w, h, rx, fill, stroke, sw)

def text(x, y, content, size=13, weight="normal", color="#fff",
         anchor="middle", font=FONT, dy=0):
    lines = content.split("\n")
    if len(lines) == 1:
        raw(f'<text x="{x}" y="{y+dy}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">'
            f'{esc(content)}</text>')
    else:
        lh = size * 1.35
        total = lh * (len(lines) - 1)
        start_y = y - total / 2 + dy
        for i, ln in enumerate(lines):
            raw(f'<text x="{x}" y="{start_y + i*lh}" font-family="{font}" '
                f'font-size="{size}" font-weight="{weight}" fill="{color}" '
                f'text-anchor="{anchor}">{esc(ln)}</text>')

def arrow(x1, y1, x2, y2, color="#666", marker="arr", sw=2.0):
    raw(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="{sw}" '
        f'marker-end="url(#{marker})"/>')

def farrow(x1, y1, x2, y2, color="#888", sw=1.6):
    """Fan arrow — straight horizontal."""
    arrow(x1, y1, x2, y2, color=color, marker="arr_sm", sw=sw)

def curved_arrow(x1, y1, x2, y2, cx, cy, color="#666", sw=2.0):
    raw(f'<path d="M{x1},{y1} Q{cx},{cy} {x2},{y2}" '
        f'fill="none" stroke="{color}" stroke-width="{sw}" '
        f'marker-end="url(#arr)"/>')

# ── SVG open ────────────────────────────────────────────────────────────────
raw(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}">')

# Defs: blur filter + arrowhead markers
raw('''<defs>
  <filter id="blur" x="-20%" y="-20%" width="140%" height="140%">
    <feGaussianBlur stdDeviation="4"/>
  </filter>
  <marker id="arr" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
    <polygon points="0 0, 10 3.5, 0 7" fill="#555"/>
  </marker>
  <marker id="arr_sm" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
    <polygon points="0 0, 8 3, 0 6" fill="#888"/>
  </marker>
  <marker id="arr_w" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
    <polygon points="0 0, 10 3.5, 0 7" fill="#fff"/>
  </marker>
  <linearGradient id="grad_cnn" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" style="stop-color:#2471A3;stop-opacity:1"/>
    <stop offset="100%" style="stop-color:#1A5276;stop-opacity:1"/>
  </linearGradient>
  <linearGradient id="grad_vit" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" style="stop-color:#239B56;stop-opacity:1"/>
    <stop offset="100%" style="stop-color:#1D6A45;stop-opacity:1"/>
  </linearGradient>
  <linearGradient id="grad_fuse" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" style="stop-color:#148F77;stop-opacity:1"/>
    <stop offset="100%" style="stop-color:#0E6B6B;stop-opacity:1"/>
  </linearGradient>
  <linearGradient id="grad_corn" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" style="stop-color:#BA4A00;stop-opacity:1"/>
    <stop offset="100%" style="stop-color:#7D3C0A;stop-opacity:1"/>
  </linearGradient>
  <linearGradient id="grad_temp" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" style="stop-color:#922B21;stop-opacity:1"/>
    <stop offset="100%" style="stop-color:#6B1414;stop-opacity:1"/>
  </linearGradient>
</defs>''')

# Background
raw(f'<rect width="{W}" height="{H}" fill="{BG}"/>')

# Subtle grid lines
for gx in range(0, W, 60):
    raw(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="{GRID}" stroke-width="1"/>')
for gy in range(0, H, 60):
    raw(f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="{GRID}" stroke-width="1"/>')

# ── Title ────────────────────────────────────────────────────────────────────
text(W//2, 44, "Calibrated DR Differential Diagnosis — Full Pipeline",
     size=22, weight="bold", color="#1A252F")
text(W//2, 68, "APTOS 2019 · Weighted Ensemble · QWK 0.906  ★  Acc 84.3%  ·  ECE 0.065  ·  Coverage 96.5%",
     size=13, color="#5D6D7E")

# ── Phase labels ────────────────────────────────────────────────────────────
phases = [
    (175,  "① Input"),
    (425,  "② Feature Extraction"),
    (730,  "③ Fusion"),
    (960,  "④ Classification"),
    (1180, "⑤ Calibration"),
    (1420, "⑥ Outputs"),
]
for px, plabel in phases:
    raw(f'<rect x="{px-70}" y="90" width="140" height="26" rx="13" '
        f'fill="#2C3E50" fill-opacity="0.08"/>')
    text(px, 107, plabel, size=11, weight="bold", color="#2C3E50")

# ── GROUP: CNN backbone group box ───────────────────────────────────────────
rect(290, 130, 310, 390, rx=14, fill=C_GRP, stroke="#B3C6E0", sw=1.5, dash="6,4")
text(445, 152, "CNN Backbone  ×  CBAM Attention", size=11, weight="bold", color="#2471A3")

# ── CNN backbone boxes ───────────────────────────────────────────────────────
# B4
raw('<rect x="299" y="161" width="292" height="80" rx="10" fill="rgba(0,0,0,0.12)"/>')
rect(295, 157, 292, 80, rx=10, fill="url(#grad_cnn)", stroke="#154360", sw=1)
text(441, 191, "EfficientNet-B4", size=14, weight="bold")
text(441, 209, "1792-d  ·  380 × 380 px  ·  IN-1k RA", size=11, color="#AED6F1")

# B5
raw('<rect x="299" y="265" width="292" height="80" rx="10" fill="rgba(0,0,0,0.12)"/>')
rect(295, 261, 292, 80, rx=10, fill="url(#grad_cnn)", stroke="#154360", sw=1)
text(441, 295, "EfficientNet-B5", size=14, weight="bold")
text(441, 313, "2048-d  ·  456 × 456 px  ·  IN-12k", size=11, color="#AED6F1")

# ConvNeXt-L
raw('<rect x="299" y="369" width="292" height="80" rx="10" fill="rgba(0,0,0,0.12)"/>')
rect(295, 365, 292, 80, rx=10, fill="url(#grad_cnn)", stroke="#154360", sw=1)
text(441, 399, "ConvNeXt-Large", size=14, weight="bold")
text(441, 417, "1536-d  ·  384 × 384 px  ·  IN-22k", size=11, color="#AED6F1")

# CBAM badge
raw('<rect x="296" y="460" width="290" height="50" rx="8" fill="#154360" fill-opacity="0.5"/>')
text(441, 478, "CBAM Attention Gate", size=11, weight="bold", color="#85C1E9")
text(441, 494, "Channel squeeze + Spatial excitation", size=10, color="#85C1E9")

# ── GROUP: ViT box ──────────────────────────────────────────────────────────
rect(290, 535, 310, 90, rx=14, fill=C_GRP2, stroke="#A9DFBF", sw=1.5, dash="6,4")
text(445, 557, "Transformer Branch", size=11, weight="bold", color="#1D6A45")
raw('<rect x="299" y="563" width="292" height="56" rx="10" fill="rgba(0,0,0,0.12)"/>')
rect(295, 559, 292, 56, rx=10, fill="url(#grad_vit)", stroke="#145A32", sw=1)
text(441, 582, "ViT-B/16", size=14, weight="bold")
text(441, 598, "768-d  ·  Patch 16×16  ·  Imagenet-21k", size=11, color="#A9DFBF")

# ── INPUT box ───────────────────────────────────────────────────────────────
raw('<rect x="39" y="368" width="122" height="104" rx="12" fill="rgba(0,0,0,0.15)"/>')
rect(35, 364, 122, 104, rx=12, fill=C_INPUT, stroke="#1A252F", sw=2)
text(96, 404, "Fundus\nImage", size=14, weight="bold")
text(96, 442, "380 – 456 px", size=10, color="#AAB7B8")

# Ben Graham badge
raw('<rect x="27" y="478" width="138" height="30" rx="8" fill="#1A252F" fill-opacity="0.7"/>')
text(96, 497, "Ben Graham + CLAHE", size=10, color="#85C1E9", weight="bold")

# ── Arrows: Input → CNN ──────────────────────────────────────────────────────
for ty in [197, 301, 405]:
    curved_arrow(157, 416, 293, ty, 230, ty, color="#888", sw=1.6)

# Input → ViT
arrow(157, 416, 293, 587, color="#888", sw=1.6)

# ── FUSION box ──────────────────────────────────────────────────────────────
raw('<rect x="654" y="332" width="156" height="166" rx="12" fill="rgba(0,0,0,0.13)"/>')
rect(650, 328, 156, 166, rx=12, fill="url(#grad_fuse)", stroke="#0E6B6B", sw=2)
text(728, 370, "Multi-Head\nAttention\nFusion", size=14, weight="bold")
text(728, 433, "512-d output", size=11, color="#A3E4D7")
text(728, 450, "4 heads · Cross-modal", size=10, color="#A3E4D7")
text(728, 467, "CNN ⊕ ViT", size=10, color="#A3E4D7")

# CNN → Fusion
for src_y in [197, 301, 405, 587]:
    farrow(589, src_y, 648, 410, color="#5D8AA8", sw=1.5)

# ── CORN box ────────────────────────────────────────────────────────────────
raw('<rect x="854" y="345" width="156" height="142" rx="12" fill="rgba(0,0,0,0.13)"/>')
rect(850, 341, 156, 142, rx=12, fill="url(#grad_corn)", stroke="#6E2C0A", sw=2)
text(928, 383, "CORN Ordinal\nClassifier", size=14, weight="bold")
text(928, 426, "4 nested binary tasks", size=11, color="#FAD7A0")
text(928, 442, "Grades 0 → 4", size=11, color="#FAD7A0")
text(928, 460, "Ordinal-aware loss", size=10, color="#FAD7A0")

arrow(808, 411, 848, 412, color="#555")

# TTA badge
raw('<rect x="850" y="494" width="156" height="30" rx="8" fill="#6E2C0A" fill-opacity="0.7"/>')
text(928, 513, "× 8-view TTA", size=11, weight="bold", color="#FAD7A0")

# ── TEMP SCALING box ────────────────────────────────────────────────────────
raw('<rect x="1058" y="345" width="152" height="142" rx="12" fill="rgba(0,0,0,0.13)"/>')
rect(1054, 341, 152, 142, rx=12, fill="url(#grad_temp)", stroke="#6B1414", sw=2)
text(1130, 383, "Temperature\nScaling", size=14, weight="bold")
text(1130, 426, "Post-hoc calibration", size=11, color="#F5B7B1")
text(1130, 442, "NLL optimisation", size=11, color="#F5B7B1")
text(1130, 460, "ECE 0.065", size=12, weight="bold", color="#F1948A")

arrow(1008, 412, 1052, 412, color="#555")

# ── OUTPUT boxes ─────────────────────────────────────────────────────────────
# helper
def out_box(x, y, w, h, fill, stroke, t1, t2, t3=None):
    raw(f'<rect x="{x+4}" y="{y+4}" width="{w}" height="{h}" rx="10" fill="rgba(0,0,0,0.13)"/>')
    rect(x, y, w, h, rx=10, fill=fill, stroke=stroke, sw=1.5)
    text(x + w//2, y + 28, t1, size=12, weight="bold")
    text(x + w//2, y + 46, t2, size=10, color="#D5D8DC")
    if t3:
        text(x + w//2, y + 62, t3, size=10, color="#D5D8DC")

out_box(1270, 155, 290, 76,  "#145A32", "#0E6B6B",
        "DR Grade Prediction", "0=No DR  1=Mild  2=Moderate", "3=Severe  4=Proliferative")
out_box(1270, 265, 290, 76,  "#4A235A", "#7D3C98",
        "APS Conformal Set", "Coverage ≥ 96.5%  (α=0.05)", "Deferral flag if |set| > 1")
out_box(1270, 375, 290, 76,  "#7E5109", "#B7770D",
        "Hypothesis GradCAM", "Top-2 competing grades", "Differential lesion heatmaps")
out_box(1270, 485, 290, 76,  "#1B2631", "#5D6D7E",
        "RAG Clinical Report", "AAO / WHO / ICO / ADA", "Evidence-grounded narrative")

# Temp → outputs
for oy in [193, 303, 413, 523]:
    curved_arrow(1206, 412, 1268, oy, 1240, oy, color="#777", sw=1.5)

# Confidence badge on grade output box
raw('<rect x="1270" y="236" width="290" height="20" rx="6" fill="#0E6B6B" fill-opacity="0.3"/>')
text(1415, 249, "Calibrated confidence  P̂(grade | image)", size=10, color="#A9DFBF")

# ── Weighted ensemble label ──────────────────────────────────────────────────
raw('<rect x="650" y="540" width="560" height="36" rx="10" fill="#2C3E50" fill-opacity="0.08" '
    'stroke="#AEB6BF" stroke-width="1" stroke-dasharray="5,3"/>')
text(930, 561, "Weighted Ensemble  [Run 2b · Run 3 · Run 4 · Run 5]  — weights [0.3, 2.5, 0.3, 2.0]",
     size=11, color="#2C3E50", weight="bold")

# ── Legend ───────────────────────────────────────────────────────────────────
legend_items = [
    (C_CNN,   "CNN Backbone"),
    (C_VIT,   "ViT Branch"),
    (C_FUSION,"Attention Fusion"),
    (C_CORN,  "Ordinal Classifier"),
    (C_TEMP,  "Temperature Scaling"),
]
lx, ly = 48, 740
text(lx - 10, ly - 12, "Component legend:", size=11, weight="bold", color="#555", anchor="start")
for i, (fc, lbl) in enumerate(legend_items):
    bx = lx + i * 230
    raw(f'<rect x="{bx}" y="{ly}" width="18" height="18" rx="4" fill="{fc}"/>')
    text(bx + 25, ly + 13, lbl, size=11, color="#333", anchor="start")

# ── Close SVG ────────────────────────────────────────────────────────────────
raw('</svg>')

svg_src = "\n".join(parts)

svg_path = "paper/figures/architecture_diagram.svg"
pdf_path = "paper/figures/architecture_diagram.pdf"
png_path = "paper/figures/architecture_diagram.png"

with open(svg_path, "w") as f:
    f.write(svg_src)
print(f"Wrote {svg_path}")

cairosvg.svg2pdf(url=svg_path, write_to=pdf_path)
print(f"Wrote {pdf_path}")

cairosvg.svg2png(url=svg_path, write_to=png_path, scale=2.0)
print(f"Wrote {png_path}")
print("Done.")
