# Calibrated Differential Diagnosis of DR via Hypothesis-Conditioned Attention

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-APTOS%202019-green)

End-to-end pipeline for 5-class diabetic retinopathy grading — calibrated grade prediction + clinical RAG report from a single fundus image.

---

## Architecture

![Architecture](assets/architecture.png)

EfficientNet/ConvNeXt + ViT-B/16 fused via multi-head cross-attention, trained with CORN ordinal loss, calibrated with temperature scaling, and wrapped in APS conformal sets (≥90% coverage guarantee).

---

## Results

| Model | Accuracy | QWK | ECE ↓ | APS Coverage |
|---|---|---|---|---|
| Run 1 — EfficientNet-B4 + ViT | 81.3% | 0.877 | — | — |
| Run 2 — EfficientNet-B5 + CBAM + ViT | 84.0% | 0.893 | — | — |
| Run 3 — ConvNeXt-Base + CBAM + ViT | 81.2% | 0.876 | — | — |
| Run 4 — ConvNeXt-Large + CBAM + ViT | 83.1% | 0.891 | — | — |
| **Weighted Ensemble** | **84.3%** | **0.906** | **0.065** | **96.5%** |

---

## Installation

```bash
git clone https://github.com/visionjain/dr-differential-diagnosis.git
cd dr-differential-diagnosis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Dataset

Download [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) and place as:

```
dataset/aptos/
├── train_images/
└── train.csv
```

---

## Usage

```bash
# Train
python src/train.py --config configs/config.yaml

# Evaluate ensemble
python src/ensemble_eval.py

# Gradio demo
python app.py
```

---

## Structure

```
src/
├── models/        # HybridDRModel, CORN ordinal loss, LesionCAM
├── calibration/   # Temperature scaling, APS conformal prediction
├── explanation/   # Hypothesis-conditioned Grad-CAM
├── rag/           # FAISS retriever + Llama3 report generation
├── train.py
├── dataset.py
└── ensemble_eval.py
```
