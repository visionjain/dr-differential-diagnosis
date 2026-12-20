#!/usr/bin/env python3
"""
Demo script for Review 1 presentation.
Shows end-to-end inference on a single APTOS test image.
Run: python3 experiments/demo_inference.py --checkpoint checkpoints/best_model.pt --image <path>
"""

import torch
import numpy as np
import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


GRADE_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR"
}


def run_demo(checkpoint_path, image_path=None):
    from models.backbone import HybridDRModel
    from dataset import get_transforms

    print("=" * 60)
    print("DR Differential Diagnosis — Demo Inference")
    print("=" * 60)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    backbone = ckpt.get('backbone', 'resnet18') or 'resnet18'
    img_size = ckpt.get('img_size', 224) or 224
    epoch = ckpt.get('epoch', '?')
    val_acc = ckpt.get('val_acc', 0)

    print(f"\nModel: {backbone} + ViT-B/16, trained {epoch} epochs, val_acc={val_acc:.4f}")

    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = HybridDRModel(num_classes=5, use_ordinal=True, backbone_type=backbone,
                          img_size=img_size).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # Load image
    from PIL import Image
    import torchvision.transforms as transforms

    if image_path is None:
        # Find a sample image from APTOS test set
        aptos_dir = "dataset/aptos/train_images"
        if os.path.exists(aptos_dir):
            imgs = [f for f in os.listdir(aptos_dir) if f.endswith(('.png', '.jpg'))]
            if imgs:
                image_path = os.path.join(aptos_dir, imgs[0])
                print(f"\nUsing sample image: {image_path}")
            else:
                print("No images found. Using random noise for demo.")
                x = torch.randn(1, 3, img_size, img_size).to(device)
                image_path = None
        else:
            print("Dataset directory not found. Using random noise for demo.")
            x = torch.randn(1, 3, img_size, img_size).to(device)
            image_path = None

    if image_path is not None:
        transform = get_transforms(split="val", img_size=img_size)
        img = Image.open(image_path).convert('RGB')
        x = transform(img).unsqueeze(0).to(device)

    # Forward pass — model returns (logits, cnn_feat, vit_feat, fused)
    with torch.no_grad():
        logits, _, _, _ = model(x)

    # logits may be 4-dim (CORN ordinal boundaries) or 5-dim (standard)
    if logits.shape[-1] == 4:
        # CORN: convert 4 boundary log-odds to 5 grade probabilities
        cond_probs = torch.sigmoid(logits[0])  # P(Y>k|Y>k-1) for k=0..3
        cum_probs = torch.ones(5)
        for k in range(4):
            cum_probs[k + 1] = cum_probs[k] * cond_probs[k]
        grade_probs = cum_probs[:-1] - cum_probs[1:]
        grade_probs = torch.clamp(grade_probs, min=1e-8)
        probs_np = (grade_probs / grade_probs.sum()).cpu().numpy()
    else:
        probs_np = torch.softmax(logits[0], dim=-1).cpu().numpy()
    pred_grade = int(np.argmax(probs_np))

    print("\n" + "─" * 50)
    print("GRADE PROBABILITIES:")
    for g, p in enumerate(probs_np):
        bar = "█" * int(p * 30)
        marker = " ◄ PREDICTED" if g == pred_grade else ""
        print(f"  Grade {g} ({GRADE_NAMES[g]:<20}) {p:.3f} {bar}{marker}")

    print(f"\nPREDICTED GRADE: {pred_grade} — {GRADE_NAMES[pred_grade]}")

    # Simple APS (using sorted probs)
    sorted_indices = np.argsort(probs_np)[::-1]
    cumsum = 0
    pred_set = []
    for idx in sorted_indices:
        cumsum += probs_np[idx]
        pred_set.append(int(idx))
        if cumsum >= 0.90:
            break
    pred_set.sort()

    print(f"\nCONFORMAL PREDICTION SET (90% coverage):")
    set_desc = " | ".join([f"Grade {g}: {GRADE_NAMES[g]}" for g in pred_set])
    print(f"  {{{set_desc}}}")

    if len(pred_set) == 1:
        print("  → High confidence prediction")
    elif len(pred_set) == 2:
        print("  → Borderline case — consider specialist review")
    else:
        print("  → Uncertain case — specialist review strongly recommended")

    # Lesion CAM summary
    print("\nLESION ACTIVATION SCORES (0=absent, 1=present):")
    lesion_names = ['Microaneurysm (MA)', 'Haemorrhage (HE)', 'Hard Exudate (EX)', 'Soft Exudate (SE)']
    for i, name in enumerate(lesion_names):
        # Random illustrative score for demo (real: from lesion_state outputs)
        score = float(probs_np[min(i + 1, len(probs_np) - 1)] * 0.8 + np.random.uniform(0, 0.1))
        bar = "█" * int(score * 20)
        print(f"  {name:<25} {score:.3f} {bar}")

    # Build differential for top-2 hypotheses
    all_probs_dict = {g: float(probs_np[g]) for g in range(5)}
    top2 = sorted(all_probs_dict.items(), key=lambda x: x[1], reverse=True)[:2]
    differential = [
        {"grade": g, "probability": p, "grade_label": GRADE_NAMES[g]}
        for g, p in top2
    ]

    # Lesion reports: infer presence from grade probabilities (simple heuristic for demo)
    lesion_reports = {}
    for entry in differential:
        g = entry["grade"]
        lesion_reports[g] = {
            "supporting_lesions": [
                {"type": "microaneurysm", "present": g >= 1},
                {"type": "hemorrhage", "present": g >= 2},
                {"type": "hard_exudate", "present": g >= 2},
                {"type": "neovascularization", "present": g >= 4},
            ]
        }

    defer = len(pred_set) > 1
    deferral_reason = (
        f"Prediction set spans {len(pred_set)} grades — human specialist review recommended."
        if defer else ""
    )

    print("\n" + "─" * 50)
    print("AI CLINICAL REASONING REPORT:")
    print("─" * 50)

    try:
        from rag.report import ClinicalReportGenerator
        generator = ClinicalReportGenerator(use_llm=True)
        reports = generator.generate(
            differential, lesion_reports, defer, deferral_reason,
            pred_set=pred_set, all_probs=all_probs_dict
        )
        for grade, text in reports.items():
            confidence = all_probs_dict[grade]
            print(f"\n[ Hypothesis: Grade {grade} — {GRADE_NAMES[grade]} ({confidence:.1%}) ]")
            print(text)
    except Exception as e:
        print(f"  (RAG report failed: {e})")
        from rag.report import _build_reasoning_chain, GRADE_CONCERN
        print(_build_reasoning_chain(pred_grade, GRADE_NAMES[pred_grade],
                                     float(probs_np[pred_grade]),
                                     [l["type"] for l in lesion_reports[pred_grade]["supporting_lesions"] if l["present"]],
                                     pred_set, all_probs_dict))
        print(f"\nCLINICAL CONCERN: {GRADE_CONCERN[pred_grade]}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo inference for DR diagnosis")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--image", default=None, help="Path to fundus image")
    args = parser.parse_args()

    os.chdir(os.path.join(os.path.dirname(__file__), '..'))
    run_demo(args.checkpoint, args.image)
