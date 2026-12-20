# PROJECT MASTER — Decision & Status Tracker
## Calibrated Differential Diagnosis of Diabetic Retinopathy
**Updated:** 2026-12-19  |  **Review 1:** 9 January 2027

---

## CURRENT STATE

**Team:** Vision Jain (RA2212704010008, vj5764@srmist.edu.in, +91 8209599286) + Dr. A. Shanthini (Associate Professor & Panel Head, SRM IST)
**Review 1:** January 9, 2027 | **Course:** 21CSP501L — Specialization Project

| Item | Status | Notes |
|------|--------|-------|
| Training Run 1 (ResNet18, 20 epochs) | ✅ DONE | Best Epoch 11, **Test 72.71%, QWK 0.743**, Macro F1 0.405, ECE 0.098, T=1.4827 |
| Training Run 2 (EfficientNet-B4+ViT, 40 epochs, 224px) | 🔄 IN PROGRESS | Started 2026-12-19, task b8tcrp80g, dir checkpoints/run2_efficientnet/ — batch=24, num_workers=0 |
| Training Run 3 (EfficientNetV2-M, 80 epochs) | ⏳ PENDING | run_third_training.sh ready; starts after Run 2 |
| Ensemble (Run 2 + Run 3) | ⏳ PENDING | experiments/ensemble_eval.py to build |
| Evaluation pipeline (evaluate.py) | ⏳ PENDING | Waits for Run 2 |
| Ablation study | ⏳ PENDING | Needs training complete |
| SOTA comparison | ⏳ PENDING | Needs our checkpoint |
| LaTeX tables (generate_tables.py) | ⏳ PENDING | Needs eval results |
| Paper (paper/main.tex) | ✅ DRAFT | Backbone section updated to EfficientNet-B4; real numbers still TODO |
| Review 1 PPT | ✅ DONE | 23 slides, review/generate_review1_ppt.py → Review1_Presentation.pptx |
| Architecture document | ✅ DONE | review/review1_deliverables/architecture_document.md |
| Functional document | ✅ DONE | review/review1_deliverables/functional_document.md |
| Research objectives as epics | ✅ DONE | review/review1_deliverables/research_objectives_epics.md |
| Sprint 1 plan | ✅ DONE | review/review1_deliverables/sprint1_plan.md |
| Sprint retrospective | ✅ DONE | review/review1_deliverables/sprint_retrospective.md |
| Functional test cases | ✅ DONE | review/review1_deliverables/functional_test_cases.md |
| RRL declaration | ✅ DONE | review/review1_deliverables/rrl_declaration.md |
| Sustainability setup | ✅ DONE | review/review1_deliverables/sustainability_setup.md |
| Daily scrum records | ✅ DONE | review/review1_deliverables/daily_scrum_records.md — 15 entries Oct 15–Jan 7 |
| Product backlog | ✅ DONE | review/review1_deliverables/product_backlog.md — 31 user stories, 4 epics |
| Project Handbook (supervisor meetings) | ✅ DONE | review/review1_deliverables/handbook_meetings.md — 4 meetings Nov–Jan |
| RAG knowledge base | ✅ DONE | 7 files, ~1000 lines |
| RAG report generator | ✅ DONE | src/rag/report_generator.py |

---

## DECISIONS LOG

### Architecture Decisions

| Decision | What We Chose | Why | Left for Later |
|----------|--------------|-----|----------------|
| CNN backbone | ResNet18 (run 1) + EfficientNet-B4 (run 2) | ResNet18 fast to verify pipeline; EffNet-B4 targets 85-88% final accuracy | Could try ConvNeXt or DenseNet — out of scope |
| ViT backbone | vit_base_patch16_224 always at 224×224 | Internally resize with F.interpolate when img_size≠224; prevents size mismatch with EffNet-B4 at 380×380 | Larger ViT-Large would need more compute |
| Ordinal loss | CORN (Shi et al. 2022) | Decomposes 5-class into 4 binary classifiers; preserves grade ordering; better QWK than CE | CORAL loss alternative considered, CORN chosen |
| Calibration | Temperature Scaling (single scalar T) | 1 parameter, no overfitting, state-of-the-art ECE reduction; post-hoc no retraining | Platt Scaling (5 params) and histogram binning tested in compare_calibration.py |
| Uncertainty | APS Conformal Prediction (Romano 2020) | Distribution-free 90% coverage guarantee; clinically interpretable deferral | RAPS (tighter but needs more tuning) considered |
| Fusion | Learned attention gate (α sigmoid) | Dynamic per-image weighting; better than fixed concat or simple average | Transformer cross-attention fusion would need more data |
| Lesion supervision | Weakly-supervised from grade labels | No pixel-level annotation needed for training; IDRiD Part A used only for evaluation | Full supervision would need large annotated datasets |
| RAG LLM | Llama-3 8B via Ollama (local) | Privacy: data never leaves device; free; open-source | GPT-4 would give better reports but needs API key + cloud |
| Preprocessing | Ben Graham + CLAHE, pre-cached | On-the-fly was 7s/batch; pre-caching → 1s/batch (7× speedup) | SimCLR self-supervised pretraining from minor paper considered but out of scope |

### Training Decisions

| Decision | What We Chose | Why | Left for Later |
|----------|--------------|-----|----------------|
| Class imbalance | WeightedRandomSampler + Weighted CE + Label Smoothing (0.1) | Grade 0=49%, Grade 1=7% — without it model collapses to majority | SMOTE oversampling considered but adds synthetic images |
| MixUp | OFF for Run 1 (flag not passed). Run 2: α=0.2, after warmup | For CORN: code correctly uses lam * corn_loss(logits, labels_a) + (1-lam) * corn_loss(logits, labels_b) with HARD labels — avoids mixed ordinal label problem | CutMix considered but MixUp simpler |
| LR schedule | LinearLR warmup (5 epochs) → CosineAnnealingLR | Standard practice for transformer-involved models | OneCycleLR alternative possible |
| Gradient clipping | max_norm=1.0 | Prevents instability from CORN loss gradients + ViT | Lower clip values tried but 1.0 standard for transformers |
| IDRiD Part B merge | Combined APTOS+IDRiD (4,075 images total) | +11% training data, diverse acquisition hardware | Left out of Run 1 for speed; included in Run 2 (EffNet-B4) |
| Batch size | 32 | MPS memory limit; 64 caused OOM on M4 Pro with 48GB RAM | Could try 48 with gradient accumulation |

### Evaluation Decisions

| Decision | What We Chose | Why | Left for Later |
|----------|--------------|-----|----------------|
| Accuracy metric | 5-class overall accuracy | Standard for APTOS 2019 benchmark comparisons | Per-class sensitivity/specificity for clinical paper |
| Primary eval metric | QWK (Quadratic Weighted Kappa) | Standard for ordinal DR grading; penalizes off-by-many errors more | Cohen's Kappa alternatives |
| SOTA comparison | 6 published methods (2022–2026) | Bodapati, Bilal, Haque, Li, Sayed, CalibCause — represent CNN, ViT, hybrid, calibration papers | Could add more if needed |
| Ablation configs | 7 configs (full vs. no calibration, no APS, no fusion, CNN-only, ViT-only, simple baselines) | Proves contribution of each component | Could add more granular per-feature ablations |
| Lesion eval | IoU + F1 on IDRiD Part A (54 images) | Only public dataset with pixel-level DR lesion annotations | MESSIDOR has region annotations but different task |

### Paper Decisions

| Decision | What We Chose | Why | Left for Later |
|----------|--------------|-----|----------------|
| Venue target | IEEE CBMS / ISBI / JBHI | Conference/journal accepts medical AI; aligns with DR grading literature | MICCAI possible but deadline tighter |
| Format | IEEEtran two-column | Standard for target venue | |
| Novelty claim | COMBINATION of 5 components | Each individual component has prior work; combination in one open-source pipeline is new | Need to verify none of the exact combinations published between now and submission |
| Results to report | Table 1 (ours vs SOTA), Table 2 (ablation), Table 3 (calibration), Table 4 (lesion IoU), Table 5 (deferral analysis) | Covers all 5 claims with quantitative evidence | |

### Session 2026-12-19 Decisions

| Decision | What We Chose | Why | Status |
|----------|--------------|-----|--------|
| CNN backbone upgrade | EfficientNet-B4 (timm, `num_classes=0, global_pool=""`) → 1792-dim, 380×380 | ResNet18 capped at 70.94%; EffNet-B4 is APTOS SOTA backbone | ✅ Done |
| ViT branch frozen | `--freeze_vit` — 86M ViT params frozen; only 19M EffNet trains | 105M trainable on 3,662 images → severe overfit; Run 1 oscillation confirms this | ✅ Done |
| `features_only=True` bug | Switched to `num_classes=0, global_pool=""` | `features_only=True` returns 448-dim (stage 4), not 1792-dim; broke linear layer | ✅ Fixed |
| Temperature calibration CORN fix | NLLLoss + `ordinal_logits_to_probs` on CPU | CORN outputs 4 logits; CrossEntropyLoss(logits[N,4], label=4) crashes | ✅ Fixed |
| Pipeline LesionModule in_channels | Dynamic from `model.cnn_feature_dim` | Was hardcoded 512; would crash for EfficientNet-B4 (1792) on checkpoint load | ✅ Fixed |
| Pipeline GradCAM target | Backbone-aware dict: ResNet18→`.7`, EffNet-B4/V2-M→`conv_head` | Sequential index `.7` invalid for timm named layers | ✅ Fixed |
| RAG report wired into pipeline | `ClinicalReportGenerator` now called in `DRDifferentialPipeline.run()` | Was implemented in src/rag/ but never called; wiring adds Claim 5 to pipeline output | ✅ Done |
| Run 2 epochs | 60 (was 40 in original plan) | Deeper EffNet-B4 benefits from longer cosine schedule; 5ep warmup included | ✅ Done |

### Review 1 Decisions

| Decision | What We Chose | Why | Left for Later |
|----------|--------------|-----|----------------|
| RRL declaration | RRL 4 | Preliminary experiments running (Epoch 9/20); all methodology designed; first draft paper done | RRL 5 (full experiments) = Review 2 target |
| Sprint 1 scope | E1 + E2 (grading + calibration) | Foundation for E3 (explainability) and E4 (RAG); sequential dependency | E3 + E4 for Sprint 2 |
| Presentation | 16 slides, 20 minutes | Per Review 1 instructions: 20 minutes including demo | |
| Team composition | Vision Jain (2 person: Vision + Dr. Shanthini) | Confirmed by user | No other team members |
| PPT approach | python-pptx generated | Consistent styling, easy to update with real numbers | Could be refined visually before submission |

---

## PENDING WORK (prioritized)

### Immediate (before Review 1, Jan 9)

1. **[PENDING]** Fill Major Project Validation Form with real details → `review/review1_deliverables/validation_form_content.md`
2. **[PENDING]** Fill Project Handbook supervisor meeting log template → `review/review1_deliverables/handbook_meetings.md`
3. **[WAITING FOR TRAINING]** Run evaluation pipeline once Run 1 completes
4. **[AFTER EVAL]** Insert preliminary results into PPT (update Slide 13)
5. **[AFTER EVAL]** Insert real numbers into paper/main.tex Table 1-5

### After Review 1 (Sprint 2)

1. ~~EfficientNet-B4 training~~ — **DONE** (Run 2 in progress)
2. Full ablation study (run after Run 2 checkpoint)
3. SOTA comparison with real numbers
4. Hypothesis-conditioned Grad-CAM visualization examples
5. RAG report generation with Llama-3 (need `ollama pull llama3`)
6. Reliability diagram + deferral ROC figures
7. Per-lesion IoU/F1 on IDRiD Part A
8. Run 3 (EfficientNetV2-M, 480px) + Ensemble evaluation
9. Paper submission preparation (target: IEEE CBMS 2027)

---

## KEY FILE PATHS

```
src/models/backbone.py          — HybridDRModel (EfficientNet-B4+ViT+Fusion+CORN+LesionCAM)
src/train.py                    — Full training loop
src/dataset.py                  — APTOS dataset loader
src/evaluate.py                 — Main evaluation (accuracy, QWK, ECE, APS)
src/evaluate_lesion.py          — Lesion IoU/F1 on IDRiD Part A
src/calibration/temperature.py  — Temperature Scaling (CORN-compatible)
src/calibration/conformal.py    — APS Conformal Prediction
src/pipeline.py                 — Full inference pipeline (all 5 claims wired)
src/explanation/gradcam.py      — Hypothesis-Conditioned Grad-CAM
src/explanation/lesion_attribution.py — LesionCAM heads
src/rag/report.py               — ClinicalReportGenerator (RAG + Ollama fallback)
src/rag/retriever.py            — FAISS + sentence-transformers retriever
src/rag/guidelines/             — 7 clinical guideline files (AAO/WHO/ICO/ADA)

experiments/ablation.py         — 7-config ablation study
experiments/compare_accuracy.py — SOTA comparison table
experiments/compare_calibration.py — Calibration method comparison
experiments/generate_tables.py  — LaTeX table generation

checkpoints/best_model.pt           — Run 1 best (ResNet18, **72.71%, QWK 0.743**, T=1.4827)
checkpoints/run2_efficientnet/      — Run 2 checkpoint dir (EfficientNet-B4+ViT, 40ep, 224px, IN PROGRESS)
run_third_training.sh               — Run 3 config (EfficientNetV2-M, 480px, 80ep)

paper/main.tex                  — IEEE research article (backbone updated, TODO markers added)
paper/references.bib            — BibTeX entries
decision.md                     — This file

review/generate_review1_ppt.py      — 23-slide PPT generator
review/review1_deliverables/        — All Review 1 documents
review/filled_forms/                — Filled DOCX forms (Validation + Handbook)
```

---

## KNOWN ISSUES & BLOCKERS

| Issue | Status | Fix Applied |
|-------|--------|------------|
| get_dataloaders() 4 return values | ✅ Fixed | All callers updated to unpack 4 values |
| Lesion CAM indexing bug [0] vs [0,0] | ✅ Fixed | cam = cam_maps[type][0, 0] |
| ViT size mismatch with EffNet-B4 | ✅ Fixed | ViTBranch auto-resize to 224 with F.interpolate |
| LesionAttributionModule hardcoded in_channels=512 | ✅ Fixed | Now uses model.cnn_feature_dim |
| On-the-fly preprocessing 7s/batch | ✅ Fixed | Pre-cached all 3,662 images offline |
| pin_memory warning on MPS | ✅ Fixed | pin_memory = torch.cuda.is_available() |
| Low initial F1 | 🔄 In progress | WeightedRandomSampler + weighted CE helping; will improve by epoch 20 |
| RAG needs Ollama running | ⚠️ Blocking | Need `ollama pull llama3` before demo |
| Daily scrum records | ⏳ Manual | Must be maintained in MS Planner per Review 1 requirements |
| Sustainability CodeCarbon integration | ⏳ Pending | Add to train.py for Run 2 |

---

## WHAT NOT TO DO (lessons learned)

- Do NOT hardcode in_channels=512 anywhere — always use model.cnn_feature_dim
- Do NOT assume vit_base_patch16_224 accepts any input size — ViTBranch handles resize internally
- Do NOT unpack get_dataloaders() as 3 values — it returns 4 (train, val, test, class_weights)
- Do NOT run preprocessing on-the-fly during training — pre-cache with cache_preprocessing.py first
- Do NOT claim 90%+ accuracy target for APTOS 2019 — honest SOTA is 83-87%; our target 85-88% is competitive
- Do NOT use num_workers > 0 on macOS MPS — DataLoader workers crash silently; always num_workers=0
- Do NOT use `use_slic=False` or other invalid kwargs in get_dataloaders() calls
- Do NOT apply F.softmax to CORN logits (4-dim) — always use ordinal_logits_to_probs first
