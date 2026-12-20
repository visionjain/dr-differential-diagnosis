#!/bin/bash
# run_experiments.sh — Run all evaluations, comparisons, and table generation after training.
# Usage: bash run_experiments.sh [--checkpoint path] [--data_dir path] [--second_run]
#
# Runs in order:
#   1. Full evaluation (accuracy, QWK, ECE, APS, deferral)
#   2. SOTA accuracy comparison
#   3. Calibration comparison (temperature vs Platt vs histogram binning)
#   4. Lesion IoU/F1 on IDRiD Part A
#   5. Ablation study (requires baselines to be trained)
#   6. LaTeX table generation
#   7. Optionally: second improved training with EfficientNet-B4 + IDRiD Part B + MixUp

set -e
cd "$(dirname "$0")"

CHECKPOINT="${1:-checkpoints/best_model.pt}"
DATA_DIR="${2:-dataset/aptos}"
RESULTS_DIR="results"
TABLES_DIR="latex_tables"
IDRID_IMAGE_DIR="dataset/idrid/B. Disease Grading/1. Original Images/a. Training Set"
IDRID_CSV="dataset/idrid/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv"
IDRID_LESION_IMAGE_DIR="dataset/idrid/A. Segmentation/1. Original Images/a. Training Set"
IDRID_LESION_MASK_DIR="dataset/idrid/A. Segmentation/2. All Segmentation Groundtruths"

PYTHON=".venv/bin/python"
mkdir -p "$RESULTS_DIR" "$TABLES_DIR"

echo "=================================================="
echo " DR Differential Diagnosis — Full Evaluation Run"
echo " Checkpoint: $CHECKPOINT"
echo " Data dir:   $DATA_DIR"
echo "=================================================="

# ------------------------------------------------------------------
# 1. Full evaluation metrics
# ------------------------------------------------------------------
echo ""
echo "[1/6] Running full evaluation..."
$PYTHON src/evaluate.py \
    --data_dir "$DATA_DIR" \
    --checkpoint "$CHECKPOINT" \
    --batch_size 32 \
    --num_workers 4 \
    --aps_coverage 0.9 \
    | tee "$RESULTS_DIR/evaluate_output.txt"

# ------------------------------------------------------------------
# 2. SOTA accuracy comparison
# ------------------------------------------------------------------
echo ""
echo "[2/6] Running SOTA accuracy comparison..."
$PYTHON experiments/compare_accuracy.py \
    --checkpoint "$CHECKPOINT" \
    --data_dir "$DATA_DIR" \
    --results_dir "$RESULTS_DIR" \
    | tee "$RESULTS_DIR/compare_accuracy_output.txt"

# ------------------------------------------------------------------
# 3. Calibration comparison (temperature vs alternatives)
# ------------------------------------------------------------------
echo ""
echo "[3/6] Running calibration comparison..."
$PYTHON experiments/compare_calibration.py \
    --checkpoint "$CHECKPOINT" \
    --data_dir "$DATA_DIR" \
    --results_dir "$RESULTS_DIR" \
    | tee "$RESULTS_DIR/compare_calibration_output.txt"

# ------------------------------------------------------------------
# 4. Lesion CAM evaluation on IDRiD Part A
# ------------------------------------------------------------------
echo ""
echo "[4/6] Running lesion IoU/F1 evaluation on IDRiD Part A..."
if [ -d "$IDRID_LESION_IMAGE_DIR" ]; then
    $PYTHON src/evaluate_lesion.py \
        --checkpoint "$CHECKPOINT" \
        --image_dir "$IDRID_LESION_IMAGE_DIR" \
        --mask_dir "$IDRID_LESION_MASK_DIR" \
        --results_dir "$RESULTS_DIR" \
        | tee "$RESULTS_DIR/evaluate_lesion_output.txt"
else
    echo "  IDRiD Part A not found at $IDRID_LESION_IMAGE_DIR — skipping lesion evaluation."
fi

# ------------------------------------------------------------------
# 5. Ablation study (requires A1-A4 baselines to be trained)
# ------------------------------------------------------------------
echo ""
echo "[5/6] Running ablation study..."
# Check if baseline checkpoints exist
if [ -f "checkpoints/simple_cnn.pt" ] && [ -f "checkpoints/simple_vit.pt" ]; then
    $PYTHON experiments/ablation.py \
        --data_dir "$DATA_DIR" \
        --checkpoint_dir checkpoints \
        --results_dir "$RESULTS_DIR" \
        | tee "$RESULTS_DIR/ablation_output.txt"
else
    echo "  Baseline checkpoints not found. Training baselines first..."
    echo "  Training A1: SimpleCNN baseline..."
    $PYTHON baselines/simple_cnn.py \
        --data_dir "$DATA_DIR" \
        --epochs 20 \
        --batch_size 32 \
        --save_path checkpoints/simple_cnn.pt 2>&1 | tail -5

    echo "  Training A2: SimpleViT baseline..."
    $PYTHON baselines/simple_vit.py \
        --data_dir "$DATA_DIR" \
        --epochs 20 \
        --batch_size 32 \
        --save_path checkpoints/simple_vit.pt 2>&1 | tail -5

    $PYTHON experiments/ablation.py \
        --data_dir "$DATA_DIR" \
        --checkpoint_dir checkpoints \
        --results_dir "$RESULTS_DIR" \
        | tee "$RESULTS_DIR/ablation_output.txt"
fi

# ------------------------------------------------------------------
# 6. Generate LaTeX tables
# ------------------------------------------------------------------
echo ""
echo "[6/6] Generating LaTeX tables..."
$PYTHON experiments/generate_tables.py \
    --results_dir "$RESULTS_DIR" \
    --output_dir "$TABLES_DIR"

echo ""
echo "=================================================="
echo " All evaluations complete."
echo " Results: $RESULTS_DIR/"
echo " Tables:  $TABLES_DIR/"
echo "=================================================="
echo ""
echo "Key files:"
ls -1 "$RESULTS_DIR"/*.json 2>/dev/null | xargs -I {} basename {}
echo ""
echo "LaTeX tables:"
ls -1 "$TABLES_DIR"/*.tex 2>/dev/null | xargs -I {} basename {}
