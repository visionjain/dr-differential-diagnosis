#!/bin/bash
# run_second_training.sh — Train EfficientNet-B4 (Run 2) + full evaluation + demo inference
#
# Run from the project root:
#   bash run_second_training.sh
#
# What this does:
#   1. Trains EfficientNet-B4 (40 epochs, img 380, ordinal + MixUp + IDRiD Part B)
#   2. Runs the full evaluation pipeline on the new checkpoint
#   3. Runs the demo inference on a sample fundus image

set -e
cd "$(dirname "$0")"

PYTHON=".venv/bin/python"
CHECKPOINT_DIR="checkpoints_effnet"
CHECKPOINT="$CHECKPOINT_DIR/best_model.pt"
DATA_DIR="dataset/aptos"

IDRID_IMAGE_DIR="dataset/idrid/B. Disease Grading/1. Original Images/a. Training Set"
IDRID_CSV="dataset/idrid/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv"

SAMPLE_IMAGE="dataset/aptos/test_images/ee544d980b5e.png"
DEMO_OUTPUT_DIR="outputs/effnet_demo"

echo "=================================================="
echo " DR Differential Diagnosis — Run 2 (EfficientNet-B4)"
echo " Backbone:    efficientnet_b4"
echo " Image size:  380"
echo " Epochs:      40 (warmup 5)"
echo " Augment:     MixUp (alpha=0.2) + Ordinal"
echo " Data:        APTOS 2019 + IDRiD Part B"
echo " Save dir:    $CHECKPOINT_DIR"
echo "=================================================="
echo ""

# ------------------------------------------------------------------
# 1. Training
# ------------------------------------------------------------------
echo "[1/3] Starting EfficientNet-B4 training..."
mkdir -p "$CHECKPOINT_DIR"

$PYTHON src/train.py \
    --data_dir "$DATA_DIR" \
    --backbone efficientnet_b4 \
    --img_size 380 \
    --use_ordinal \
    --epochs 40 \
    --batch_size 16 \
    --num_workers 4 \
    --warmup_epochs 5 \
    --use_mixup \
    --mixup_alpha 0.2 \
    --save_dir "$CHECKPOINT_DIR" \
    --idrid_image_dir "$IDRID_IMAGE_DIR" \
    --idrid_csv "$IDRID_CSV"

echo ""
echo "Training complete. Checkpoint saved to: $CHECKPOINT"

# ------------------------------------------------------------------
# 2. Full evaluation pipeline (reuses run_experiments.sh)
# ------------------------------------------------------------------
echo ""
echo "[2/3] Running full evaluation pipeline on EfficientNet-B4 checkpoint..."
bash run_experiments.sh "$CHECKPOINT" "$DATA_DIR"

# ------------------------------------------------------------------
# 3. Demo inference on a sample image
# ------------------------------------------------------------------
echo ""
echo "[3/3] Running demo inference on sample image: $SAMPLE_IMAGE"
mkdir -p "$DEMO_OUTPUT_DIR"

$PYTHON demo.py \
    --image "$SAMPLE_IMAGE" \
    --checkpoint "$CHECKPOINT" \
    --coverage 0.9 \
    --output_dir "$DEMO_OUTPUT_DIR"

echo ""
echo "=================================================="
echo " Run 2 complete."
echo " Checkpoint:    $CHECKPOINT"
echo " CAM overlays:  $DEMO_OUTPUT_DIR/"
echo "=================================================="
