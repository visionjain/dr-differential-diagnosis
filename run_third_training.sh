#!/bin/bash
# Run 3: EfficientNetV2-M, 480px, 80 epochs
# Stronger backbone for ensemble with Run 2 → targets 88-91% combined
set -e

echo "=== Run 3: EfficientNetV2-M + ViT, 480px, 80 epochs ==="
echo "Expected: 86-89% solo, 88-91% ensembled with Run 2"

cd "$(dirname "$0")"

.venv/bin/python src/train.py \
  --data_dir dataset/aptos \
  --backbone efficientnetv2_m \
  --use_ordinal \
  --epochs 80 \
  --img_size 480 \
  --batch_size 8 \
  --num_workers 4 \
  --save_dir checkpoints/run3_efficientnetv2 \
  2>&1

echo ""
echo "=== Run 3 complete — now build ensemble ==="
echo "Run: python experiments/ensemble_eval.py \\"
echo "  --checkpoints checkpoints/run2_efficientnet/best_model.pt checkpoints/run3_efficientnetv2/best_model.pt \\"
echo "  --data_dir dataset/aptos"
