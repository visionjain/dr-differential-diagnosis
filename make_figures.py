"""Regenerate paper figures with fixes and add architecture diagram."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.patheffects as pe

FIGURES_DIR = "paper/figures"

# ── 1. Fix perclass_f1.pdf: move legend so it doesn't overlap No DR bar ──────

with open("results/ensemble_weighted_b.json") as f:
    res = json.load(f)

classes = ["No DR (0)", "Mild (1)", "Moderate (2)", "Severe (3)", "Prolif. (4)"]
# F1 per class from report
f1_scores = [0.979, 0.645, 0.782, 0.333, 0.557]
colors = ["#4472C4", "#70AD47", "#FFC000", "#FF0000", "#7030A0"]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(classes, f1_scores, color=colors, height=0.6, edgecolor="white")

# Annotate values to the right of each bar
for bar, val in zip(bars, f1_scores):
    ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", fontsize=11, fontweight="bold")

mean_f1 = np.mean(f1_scores)
ax.axvline(mean_f1, color="gray", linestyle="--", linewidth=1.5)

ax.set_xlabel("F1 Score", fontsize=12)
ax.set_xlim(0, 1.12)
ax.set_title("Per-Class F1 Score (Weighted Ensemble)", fontsize=13, fontweight="bold")
ax.grid(axis="x", alpha=0.3, linestyle=":")

# Place legend in UPPER LEFT to avoid overlapping any bar
ax.legend(
    [plt.Line2D([0], [0], color="gray", linestyle="--", linewidth=1.5)],
    [f"Mean F1 = {mean_f1:.3f}"],
    loc="upper left",
    fontsize=10,
    framealpha=0.9,
)

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/perclass_f1.pdf", bbox_inches="tight")
plt.close()
print("Saved perclass_f1.pdf")

# ── 2. Architecture diagram ───────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis("off")

def box(ax, x, y, w, h, text, facecolor, fontsize=9, textcolor="white", style="round,pad=0.1"):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle=style,
                           facecolor=facecolor, edgecolor="white", linewidth=1.5,
                           zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=textcolor, fontweight="bold", zorder=4,
            multialignment="center")

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#555555",
                                lw=1.6, mutation_scale=14),
                zorder=2)

BLUE   = "#2E5FA3"
GREEN  = "#2D7D46"
ORANGE = "#C06000"
PURPLE = "#6A2C8E"
RED    = "#B22222"
TEAL   = "#1E7B8C"
GRAY   = "#5A5A5A"

# Input
box(ax, 1.0, 3.5, 1.4, 0.7, "Fundus\nImage\n(380–456 px)", "#444444")

# CNN branch
box(ax, 3.1, 5.0, 2.2, 0.65, "EfficientNet-B4\n(1792-d, 380px)", BLUE, fontsize=8.5)
box(ax, 3.1, 4.0, 2.2, 0.65, "EfficientNet-B5\n(2048-d, 456px)", BLUE, fontsize=8.5)
box(ax, 3.1, 3.0, 2.2, 0.65, "ConvNeXt-L\n(1536-d, 384px)", BLUE, fontsize=8.5)

# CBAM label
ax.text(3.1, 2.3, "CBAM Attention\n(Channel + Spatial)", ha="center", va="top",
        fontsize=8, color=BLUE, style="italic")

# ViT branch
box(ax, 3.1, 1.5, 2.2, 0.65, "ViT-B/16\n(768-d, patch 16×16)", GREEN, fontsize=8.5)

# bracket / group label for CNN
ax.annotate("", xy=(2.1, 2.7), xytext=(2.1, 5.3),
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=1))
ax.text(1.85, 4.0, "CNN\nBranch", ha="center", va="center", fontsize=8, color=BLUE,
        rotation=90, fontweight="bold")

# arrows: input → CNN/ViT
for y_target in [5.0, 4.0, 3.0, 1.5]:
    arrow(ax, 1.7, 3.5, 2.0, y_target)

# Fusion
box(ax, 5.9, 3.5, 1.9, 1.5,
    "Multi-Head\nAttention\nFusion\n(512-d)", TEAL)

# arrows: CNN/ViT → Fusion
for y_src in [5.0, 4.0, 3.0, 1.5]:
    arrow(ax, 4.2, y_src, 5.0, 3.5)

# CORN ordinal
box(ax, 8.1, 3.5, 1.9, 0.9, "CORN Ordinal\nClassifier\n(4 nested tasks)", ORANGE)
arrow(ax, 6.85, 3.5, 7.15, 3.5)

# Temperature Scaling
box(ax, 10.1, 3.5, 1.7, 0.75, "Temperature\nScaling\n(ECE 0.065)", RED)
arrow(ax, 9.05, 3.5, 9.25, 3.5)

# Output branches
box(ax, 12.2, 5.6, 1.9, 0.72, "DR Grade\n(0–4) + Conf.", "#2D7D46")
box(ax, 12.2, 4.4, 1.9, 0.72, "APS Conformal\nPrediction Set\n(96.5% cov.)", PURPLE)
box(ax, 12.2, 3.1, 1.9, 0.72, "Hypothesis\nGradCAM\n(Lesion IoU)", "#7B3F00")
box(ax, 12.2, 1.9, 1.9, 0.72, "RAG Clinical\nReport\n(AAO/WHO)", GRAY)

for y_out in [5.6, 4.4, 3.1, 1.9]:
    arrow(ax, 10.95, 3.5, 11.25, y_out)

# TTA note
ax.text(8.1, 2.4, "× 8 TTA", ha="center", va="center", fontsize=8,
        color=ORANGE, fontstyle="italic",
        bbox=dict(facecolor="white", edgecolor=ORANGE, boxstyle="round,pad=0.2", alpha=0.9))
ax.annotate("", xy=(8.1, 2.65), xytext=(8.1, 2.9),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2, mutation_scale=10))

# Title
ax.text(7.0, 6.75, "DR Differential Diagnosis Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#222222")

# Step labels
for x, label in [(3.1, "Feature\nExtraction"), (5.9, "Fusion"), (8.1, "Classification"), (10.1, "Calibration")]:
    ax.text(x, 6.3, label, ha="center", va="center", fontsize=8, color="#888888",
            fontstyle="italic")

plt.tight_layout(pad=0.3)
plt.savefig(f"{FIGURES_DIR}/architecture_diagram.pdf", bbox_inches="tight", dpi=150)
plt.savefig(f"{FIGURES_DIR}/architecture_diagram.png", bbox_inches="tight", dpi=150)
plt.close()
print("Saved architecture_diagram.pdf + .png")

print("All figures done.")
