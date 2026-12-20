#!/bin/bash
# Quick training status check
LOG="/private/tmp/claude-501/-Users-I781008-personal/ed7f02a9-8be5-4258-a01a-dd57ce052d3e/tasks/bkp636gjn.output"

echo "=== Run 2: EfficientNet-B4+ViT (60 epochs, 380px) ==="
if [ -f "$LOG" ]; then
    grep -E "Epoch [0-9]+/60|Val Acc|Saved best|Training complete|Error|Traceback" "$LOG" | tail -20
else
    echo "Log not found — training may not have started yet"
fi

echo ""
echo "=== Best checkpoints ==="
ls -lh checkpoints/best_model.pt 2>/dev/null && echo "  Run 1 (ResNet18): checkpoints/best_model.pt"
ls -lh checkpoints/run2_efficientnet/best_model.pt 2>/dev/null && echo "  Run 2 (EfficientNet-B4): checkpoints/run2_efficientnet/best_model.pt"

echo ""
echo "=== GPU / Process ==="
ps aux | grep "train.py" | grep -v grep | awk '{print "  PID "$2" — "$11" "$12" "$13" "$14}'
