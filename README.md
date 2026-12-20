# Calibrated Differential Diagnosis of DR via Hypothesis-Conditioned Attention

> **M.Tech Specialization Project** · SRM Institute of Science and Technology  
> Vision Jain · Supervisor: Dr. A. Shanthini

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-APTOS%202019-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

An end-to-end, open-source pipeline for **5-class diabetic retinopathy (DR) grading** that combines ordinal deep learning, post-hoc calibration, conformal prediction, and hypothesis-conditioned explainability — producing both a calibrated grade prediction and a clinical RAG report from a single fundus image.

---

## Architecture

![Architecture](assets/architecture.png)

The pipeline fuses an EfficientNet/ConvNeXt CNN branch (with CBAM attention) and a ViT-B/16 branch via multi-head cross-attention, trains with **CORN ordinal loss**, applies **temperature scaling** for calibration, and wraps predictions in an **APS conformal set** to guarantee ≥90% coverage.

---

## Key Results

| Model | Accuracy | QWK | ECE ↓ | APS Coverage |
|---|---|---|---|---|
| Run 1 — EfficientNet-B4 + ViT | 81.3% | 0.877 | — | — |
| Run 2 — EfficientNet-B5 + CBAM + ViT (IN-21k) | 84.0% | 0.893 | — | — |
| Run 3 — ConvNeXt-Base + CBAM + ViT (CLIP) | 81.2% | 0.876 | — | — |
| Run 4 — ConvNeXt-Large + CBAM + ViT (IN-22k) | 83.1% | 0.891 | — | — |
| **Weighted Ensemble (ours)** | **84.3%** | **0.906** | **0.065** | **96.5%** |

Deferral rate: **46.5%** (cases where the conformal set size > 1, flagged for clinician review).

### Training Curves

![Training Curves](assets/training_curves.png)

### Calibration Diagram

![Calibration](assets/calibration.png)

---

## Five Technical Claims

1. **Hypothesis-conditioned Grad-CAM** — per-grade heatmaps that show *why* each competing hypothesis is considered, not just the top prediction.
2. **CORN ordinal loss** — 4 nested binary classifiers that respect DR's inherent grade ordering during training.
3. **Temperature-scaled calibration** — post-hoc NLL minimisation to align predicted confidence with empirical accuracy (ECE 0.065).
4. **APS conformal prediction** — distribution-free ≥90% coverage guarantee with a principled deferral mechanism (α = 0.1).
5. **RAG clinical report** — FAISS + sentence-transformers + Llama3, grounded in AAO/WHO/ICO/ADA guidelines.

---

## Installation

```bash
git clone https://github.com/visionjain/dr-differential-diagnosis.git
cd dr-differential-diagnosis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Key dependencies:** PyTorch ≥ 2.0, timm, torchvision, sentence-transformers, faiss-cpu, gradio, openai-whisper, python-docx

---

## Dataset

Download [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) from Kaggle and place it as:

```
dataset/
└── aptos/
    ├── train_images/
    └── train.csv
```

Preprocessing (Ben Graham + CLAHE) runs automatically on first use via `src/cache_preprocessing.py`.

---

## Training

```bash
# Single run (edit configs/config.yaml for backbone choice)
python src/train.py --config configs/config.yaml

# Full experiment suite
bash run_experiments.sh
```

Runs use **MixUp + CutMix** (α=0.4), **RandAugment**, **SWA** (epoch ~40), and **TTA** (8 flips/rotations) at inference. Checkpoints saved to `checkpoints/`.

---

## Evaluation

```bash
# Single model
python src/evaluate.py --checkpoint checkpoints/run2b_differential_lr/best_model.pt

# Weighted ensemble (all 4 runs)
python src/ensemble_eval.py

# Lesion detection evaluation
python src/evaluate_lesion.py
```

---

## Inference & Demo

```bash
# Gradio web app
python app.py
```

Upload a fundus image → get a DR grade (0–4), calibrated confidence, conformal prediction set, hypothesis-conditioned heatmaps, and a RAG-generated clinical report.

---

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── backbone.py        # HybridDRModel: CNN + ViT + CBAM + attention fusion
│   │   ├── ordinal.py         # CORN ordinal loss & grade recovery
│   │   └── lesion_heads.py    # LesionCAMHead (MA, HE, EX, NV)
│   ├── calibration/
│   │   ├── temperature.py     # Temperature scaling (NLL loss)
│   │   └── conformal.py       # APS conformal prediction sets
│   ├── explanation/
│   │   ├── gradcam.py         # Hypothesis-conditioned Grad-CAM
│   │   └── lesion_attribution.py
│   ├── rag/
│   │   ├── retriever.py       # FAISS + sentence-transformers
│   │   ├── report.py          # Llama3 report generation
│   │   └── guidelines/        # AAO / WHO / ICO / ADA guidelines
│   ├── train.py
│   ├── dataset.py             # Ben Graham preprocessing + augmentation
│   ├── evaluate.py
│   └── ensemble_eval.py
├── baselines/                 # Comparison models (SimpleCNN, SimpleViT, etc.)
├── experiments/               # Ablation, significance tests, table generation
├── results/                   # JSON/txt evaluation outputs
├── configs/config.yaml
├── app.py                     # Gradio demo
└── requirements.txt
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{jain2027calibrated,
  title   = {Calibrated Differential Diagnosis of DR via Hypothesis-Conditioned Attention},
  author  = {Jain, Vision and Shanthini, A.},
  year    = {2027},
  note    = {M.Tech Specialization Project, SRM Institute of Science and Technology}
}
```

---

**Datasets used:** APTOS 2019 (Kaggle) · IDRiD (IEEE Dataport)  
**Guidelines:** AAO Preferred Practice Patterns · WHO DR Guidelines · ICO Guidelines · ADA Standards of Care
