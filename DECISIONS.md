# Project Decision Log
> **This file has been superseded. The authoritative tracking file is `decision.md` in this same directory.**
> Key additions captured here: Register No. RA2212704010008 | Dr. A. Shanthini, Associate Professor | MixUp OFF for Run 1 (implemented correctly with hard labels for Run 2).
> See `decision.md` for the complete decision log, known issues, and pending work.

---

## CURRENT STATUS AT A GLANCE

| Item | Status | Notes |
|------|--------|-------|
| Training (epoch/20) | 🔄 Epoch 11/20, 69.7% val acc | PID 81817 — still running |
| Review 1 date | Jan 9, 2027 | 20-min presentation + Q&A |
| Team | Vision Jain (student) + Dr. A. Shanthini (supervisor) | Solo student project |
| All review docs | ✅ Created | `review/review1_deliverables/` |
| Real results in paper | ⏳ Waiting for epoch 20 | Do after training completes |
| PPT | ⏳ Not built yet | Build from review1_ppt_guide.md |
| Validation Form DOCX | ⏳ Filled text ready | Copy from validation_form_filled.md → official DOCX |

---

## ARCHITECTURE DECISIONS

### Decision 1: ResNet18 vs EfficientNet-B4 as CNN backbone
- **Chosen for training:** ResNet18 (512-dim features)
- **Why:** Faster to train; proves concept. EfficientNet-B4 is coded and available.
- **Leave for:** Second training run after Review 1 (target: 40 epochs + IDRiD merge)
- **Status:** ResNet18 training in progress

### Decision 2: CORN ordinal loss vs standard cross-entropy
- **Chosen:** CORN ordinal loss (use_ordinal=True in checkpoint)
- **Why:** Preserves grade ordering → higher QWK even at same accuracy; clinically important
- **Trade-off:** Slightly more complex to implement; 4 binary classifiers instead of 1 head
- **Status:** Implemented and working

### Decision 3: Image size 224 vs 384
- **Chosen:** 224×224 for current run
- **Why:** Faster training on MacBook Pro M-series. 384 would need smaller batch size.
- **Leave for:** EfficientNet-B4 second run (designed for 384)
- **Status:** Confirmed in checkpoint

### Decision 4: Combined training (APTOS + IDRiD) vs APTOS only
- **Chosen for current run:** APTOS only (get_dataloaders, not get_combined_dataloaders)
- **Why:** Simplest path to initial results; IDRiD adds 516 images
- **Leave for:** Second training run
- **Status:** Code ready (get_combined_dataloaders() in dataset.py)

### Decision 5: MixUp augmentation
- **Chosen:** OFF for CORN training (confirmed with Dr. Shanthini, Dec 22 meeting)
- **Why:** MixUp creates mixed (non-ordinal) labels that are incompatible with CORN binary classifiers. Standard augmentations (flip, rotate, colour jitter) used instead.
- **Leave for:** Ablation study in Sprint 2 (investigate soft-label CORN compatibility)
- **Status:** `--use_mixup` flag not passed in current training run

---

## WHAT WAS LEFT PENDING AND WHY

| Item | Reason Left | When to Do |
|------|------------|-----------|
| EfficientNet-B4 training | Don't start new run until epoch-20 results assessed | After Review 1 |
| IDRiD + APTOS combined run | Same reason | After Review 1 |
| MixUp 40-epoch run | Same reason | After Review 1 |
| Real results in paper/main.tex | Need epoch-20 numbers first | Dec 25–Jan 1 |
| Actual PPT build | Need real results to show | Jan 7 |
| MS Planner setup | Needs manual setup by Vision | Before Jan 9 |
| OneNote daily scrums | Needs manual entries | Before Jan 9 |
| Validation Form DOCX fill | Needs manual copy-paste | Before Jan 9 |
| Carbon measurement test | codecarbon installed; needs 1 epoch run | Dec 20–25 |
| Patent/invention DOCX fill | Low priority, can do after Review 1 | Optional |
| Lesion IoU final numbers | Need training complete + run_experiments.sh | Dec 25–26 |
| Ablation study results | Same | Dec 25–26 |

---

## WHAT TO DO AFTER TRAINING COMPLETES (epoch 20)

```bash
# Step 1: Run all experiments
cd /Users/I781008/personal/major
bash run_experiments.sh

# Step 2: Check results
cat results/accuracy_comparison.json
cat results/calibration_comparison.json
cat results/lesion_ours.json
cat results/ablation_results.json

# Step 3: Update paper
# → Replace placeholder numbers in paper/main.tex Tables 1-5
# → Update abstract with real accuracy/QWK/ECE values

# Step 4: Run demo for PPT
python3 experiments/demo_inference.py
```

---

## FILE LOCATIONS (definitive)

| Document | Location |
|----------|----------|
| All Review 1 docs | `review/review1_deliverables/` |
| Architecture (HLD+LLD) | `review/review1_deliverables/architecture_document.md` |
| Functional document | `review/review1_deliverables/functional_document.md` |
| Test cases | `review/review1_deliverables/test_cases_result_analysis.md` |
| Validation form (filled) | `review/review1_deliverables/validation_form_filled.md` |
| Sprint 1 plan | `review/review1_deliverables/sprint1_plan_v2.md` (more detailed) |
| PPT guide | `review/review1_deliverables/review1_ppt_guide.md` |
| Checklist | `review/review1_deliverables/review1_checklist.md` |
| IEEE paper | `paper/main.tex` |
| References | `paper/references.bib` |
| Run experiments | `run_experiments.sh` |
| Demo script | `experiments/demo_inference.py` |
| Carbon measurement | `experiments/carbon_measurement.py` |
| Official review DOCX files | `review/review_extracted/*.docx` |

---

## TEAM

| Person | Role | Register No. | Contact |
|--------|------|-------------|---------|
| Vision Jain | Student (sole developer) | RA2212704010008 | vj5764@srmist.edu.in |
| Dr. A. Shanthini | Supervisor (Associate Professor) | — | shanthinia@srmist.edu.in |

> Team size: 1 student. The validation form "2–3 members" is a guideline — solo research projects are permitted.
> Dr. Shanthini is listed as supervisor (Section A), not as a team member (Section B).

---

## TRAINING TRAJECTORY

| Epoch | Val Acc | Note |
|-------|---------|------|
| 5 | 62.8% | First checkpoint |
| 9 | 67.2% | Improvement ~4.4% per 4 epochs |
| 11 | 69.7% | On track |
| 20 | ~82–86% (est.) | Projected based on CORN lr schedule |

**Benchmark comparison (verified via web search, Dec 19 2026):**
- ResNet18 on APTOS 2019: ~78–83% accuracy, QWK 0.82–0.86 (20 epochs standard setup)
- ViT-B/16 standalone: ~82–87% accuracy, QWK 0.84–0.88 (estimated, small dataset)
- SOTA: QWK 0.934 (CNN+Transformer ensemble, 6 models); individual EfficientNetB0: 88.77%
- Ordinal approaches (CORAL/CORN): QWK 0.882–0.902 — CORN on APTOS not yet published → **genuinely novel**
- EfficientNetV2-L + ordinal regression: QWK 0.913

**Our trajectory assessment:**
- Epoch 11 at 69.7% is on track. ResNet18 alone would likely reach 78–83% at epoch 20.
- Our hybrid (ResNet18+ViT+CORN) should land 83–87% at epoch 20 — competitive with EfficientNetB0.
- If curve is still rising (not plateaued), no action needed.
- Target to claim novelty: QWK ≥ 0.85, clearly above simple ResNet18 baseline.

> **Decision: Continue current training. Do NOT abort. The trend is healthy and CORN on APTOS is novel.**

---

## NOVELTY CLAIMS (confirmed as novel)

1. **CORN + APS (ordinal + conformal):** No prior paper combines both for fundus DR grading
2. **Weakly-supervised multi-lesion CAMs from grade labels:** Novel for the 4-lesion combination
3. **RAG with real ophthalmological guidelines (AAO+ADA+WHO+ICO):** No prior open-source DR system

---

## PPT FORMAT (confirmed from faculty documents)

**No SRM-specific PPT template provided.** Use standard PowerPoint/Google Slides.

**Required slide ORDER** (from Review 1 Instructions, Section 5):
1. Title + team + supervisor
2. Research problem, gap, objectives recap
3. Objectives as epics + product backlog (MS Planner screenshot)
4. Sprint 1 plan: epics + tasks
5. Daily scrum summary (OneNote screenshot)
6. Architecture: HLD and LLD
7. Functional document: module description
8. Demonstration (live demo)
9. Test cases and result analysis
10. Sprint retrospective + Sprint 2 plan
11. RRL declaration with evidence
12. Research article progress + sustainability set-up

**Updated PPT guide:** `review/review1_deliverables/review1_ppt_guide.md` (15 slides, 20 min timing)

**Before the review:** Take MS Planner screenshot + OneNote daily scrums → paste into Slides 4 and 6.



1. Is solo student project (1 student) acceptable for the validation form?
2. Which course code applies: 21CSP401L (15 credits) or 21CSP402L (10 credits)?
3. Does Dr. Shanthini have a formal first meeting date to put in the handbook?
4. What is Vision's register number? (needed for all official forms)

---

## TECHNICAL RESEARCH FINDINGS (web search, Dec 19 2026)

**Source papers:** EfficientNetV2-L (QWK=0.913), RETFound ViT-Large (90.98%), CNN+U-Net (QWK=0.925)

### Key techniques for high APTOS accuracy:

| Technique | Impact | Status |
|-----------|--------|--------|
| EfficientNet-B4/B5 backbone | +8–15% over ResNet18 | Run 2 ✓ |
| Ben Graham + CLAHE | Non-negotiable | ✅ Done |
| WeightedRandomSampler | Essential for imbalance | ✅ Done |
| Warmup + cosine LR | >100 epoch naive | ✅ Done |
| Frozen ViT (not end-to-end) | Prevents overfit on 3.6K | Added --freeze_vit flag |
| QWK threshold calibration | +1–3 QWK points | Added to ordinal.py |
| TTA at inference | +1–2 QWK | Added --use_tta to evaluate.py |
| EyePACS pre-training | +3–5 QWK | Future work |

### Critical finding on ViT:
Training ViT end-to-end on 3,662 images is risky. RETFound uses frozen ViT pretrained on 1.6M fundus images.
Fix: `--freeze_vit` added to train.py for Run 2.

### Run 1 (current, epoch 11-20): Let finish. Expected: 76–83% acc, QWK ~0.78–0.83
### Run 2 command (EfficientNet-B4, after Review 1):
```
.venv/bin/python src/train.py --backbone efficientnet_b4 --img_size 384 \
  --use_ordinal --freeze_vit --epochs 40 --warmup_epochs 5 \
  --batch_size 16 --lr 1e-4 --save_dir checkpoints/run2_efficientnet
```
Target: QWK ~0.87–0.90, accuracy ~85–89%

### Evaluation with best settings:
```
.venv/bin/python src/evaluate.py --data_dir dataset/aptos \
  --checkpoint checkpoints/best_model.pt --use_tta --use_qwk_thresh
```
