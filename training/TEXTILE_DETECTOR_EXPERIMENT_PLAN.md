# SmartWaste AI — Phase 5, Step 4: Binary Textile Detector Experiment Plan

> **Status:** Experimental Design Only — **No textile detector has been trained or integrated.**  
> **Integrity Notice:** This specification reuses the frozen Phase 4 feature-extraction and CPU training architecture without modifying `training/outputs/five_class_head/best_five_class_head.pt`, `evaluation/results/ood_detection/locked_thresholds.json`, `model.py`, `config.py`, `utils/preprocessing.py`, or `utils/prediction.py`. RealWaste splits are NOT treated as independent external validation evidence.

---

## 1. Grounding in Existing Components & Prior Diagnosis

Phase 5 Step 3 ([textile_investigation_report.txt](../evaluation/results/ood_detection/textile_investigation_report.txt)) established why unsupervised OOD detection (`Mahalanobis + Energy`) fails on `Textile Trash` (`78.62%` calibration false acceptance; `81.76%` final-eval false acceptance):

1. **Primary Confusions:** Textiles are predominantly routed to `paper` (`70/159 = 44.03%`, mean confidence `0.740`), `metal` (`38/159 = 23.90%`), and `plastic` (`36/159 = 22.64%`).
2. **Unsupervised Geometry Blindness vs. Latent Linear Signal:** In unsupervised shared-covariance Mahalanobis space, `91.82%` of calibration textiles fall inside the Validation ID 95th-percentile radius (AUROC `0.6800`; per-class covariance/k-NN plateau at `0.70–0.75`). However, a diagnostic 5-fold CV linear probe on the **same frozen 768-D SigLIP embeddings** reached `0.9818` AUROC inside RealWaste, demonstrating that discriminative textile visual directions exist in the frozen backbone if supervised with **independently collected, multi-environment data**.

Existing pipeline conventions reused directly in this experiment:
- **Frozen Vision Backbone & Preprocessing:** `introvoyz045/Trash-Net` (`SiglipVisionTransformer` via `model.load_model`, `SiglipImageProcessorFast` at `224×224`, rescale `1/255`, mean/std `0.5`) and `extract_mean_pooled_batch()` (`torch.mean(last_hidden_state, dim=1) -> [B, 768]`) from [training/extract_features.py](extract_features.py).
- **CPU Resource Safety Conventions:** `batch_size <= 2`, `num_threads = 4`, `num_workers = 0` on Windows, `DEFAULT_MIN_AVAILABLE_RAM_GB = 1.5`, incremental extraction + `.pt` feature caching on CPU.
- **Training & Isolation Conventions:** Seed `42`, deterministic initialization/loading (`training/classifier_head.py`), AdamW + early stopping (`training/train_head.py`), and immutable threshold locking (`evaluation/calibrate_ood_thresholds.py`).

---

## 2. Proposed Binary Task & Ambiguous Mixed-Material Policy

### 2.1 Binary Target Classes

| `binary_label` | Scope & Material Inclusion Criteria | Target Semantics |
| --- | --- | --- |
| `textile` | Clothing (shirts, pants, jackets), fabric scraps, socks, knit/fabric gloves, towels and rags, disposable nonwoven masks and wipes, woven polypropylene (PP) sacks, tarpaulins, soft fabric bags/pouches, and verified textile-dominated waste. | Items that should **not** be routed into standard paper, metal, plastic, cardboard, or glass recycling streams by the 5-class head. |
| `non_textile` | Cardboard, glass, metal, paper, plastic, food organics, vegetation, and other clearly non-textile waste materials (including hard negatives visually resembling fabric, such as crumpled/wet paper, plastic films/bags, and metal foil). | Known ID recyclables plus non-textile OOD organics/materials that must **not** trigger false textile alarms. |
| `ambiguous_review` *(audit-only, not auto-trained)* | Borderline composite or multi-material objects where textile vs. polymer/rubber/paper dominance is unclear (e.g., molded PVC/rubber rainboots with textile lining, coated nitrile gloves, heavy plastic-laminated pouches, wet fused paper-cloth bundles). | **Never auto-labeled.** Excluded from core binary supervised loss; retained only for separate ambiguity stress-testing and human-review policy auditing. |

### 2.2 Explicit Composite & Mixed-Waste Annotation Policy

Because Phase 5 Step 3 visual inspection identified footwear (`Textile Trash_127/148/202/207/272.jpg`), coated work gloves (`_29/30.jpg`), and synthetic meshes/pouches (`_76/143.jpg`) inside RealWaste `Textile Trash`, this experiment prohibits automatic folder-based or heuristic labeling:

1. **No Auto-Labeling of Composites:** Any item exhibiting visible hard polymer/rubber soles, heavy plastic coating, metallic hardware, or mixed non-fabric components **must** be flagged `is_mixed = true`.
2. **Dual-Annotator Consensus Rule:** Every `is_mixed = true` item requires independent review by two annotators (`annotator_id` tracked in dual-review audit log before consolidating canonical row).
   - **Rule A (Textile-Dominant Hazard):** If fabric/fiber constitutes the primary surface area (`>= 50%` visible material or structural body, e.g., canvas sneakers, fabric gloves with thin palm dip) and facility guidelines classify it as textile/soft-goods contamination, label `binary_label = textile`, `is_mixed = true`, `annotation_status = verified`.
   - **Rule B (Polymer/Non-Textile-Dominant Composite):** If rigid molded plastic/rubber dominates the visible outer shell (e.g., solid PVC/rubber rainboot), do **not** label as pure `textile` for primary training unless consensus policy explicitly covers footwear; default to `binary_label = ambiguous_review`, `is_mixed = true`, `annotation_status = ambiguous_review`.
   - **Rule C (Disagreement Escalation):** Any inter-annotator disagreement defaults immediately to `annotation_status = ambiguous_review` and is excluded from primary train/validation optimization until adjudicated.

---

## 3. Dataset Specification & Annotation Schema

All newly collected images must be gathered **independently of RealWaste / Whyte's Gully**. Do **not** fabricate placeholder images or synthetic labels.

### 3.1 Required Positive & Hard-Negative Coverage

#### Textile Positives (`binary_label = textile`)
Must span **8 explicit `material_subtype` categories**:
1. `cotton_garment` (T-shirts, denim, cotton shirts/trousers, socks)
2. `synthetic_garment` (polyester/nylon sportswear, fleece, knitwear)
3. `towel_rag` (terry towels, dishcloths, stained workshop/cleaning rags)
4. `nonwoven_mask_wipe` (surgical/FFP masks, wet wipes, spunbond nonwoven sheets)
5. `woven_pp_sack` (woven polypropylene grain/feed/builder sacks)
6. `tarpaulin` (reinforced PE/PVC tarp sheets and coated webbing)
7. `fabric_glove` (cotton/knit work gloves, textile winter/gardening gloves)
8. `mixed_soiled_textile` (wet, stained, torn, compressed, or multi-fabric textile bundles verified under Section 2.2)

#### Hard Negatives & Non-Textile Controls (`binary_label = non_textile`)
Must span visual lookalikes identified from `paper` (`44.03%`), `metal` (`23.90%`), and `plastic` (`22.64%`) confusions:
1. `crumpled_wet_paper` (crushed napkins, paper towels, wet/stained office paper, tissue sheets)
2. `plastic_bag_film` (grocery bags, opaque LDPE/HDPE wrap, bubble wrap, flexible pouches)
3. `metal_foil` (crushed aluminum foil, metallic wrappers, matte/scratched sheet metal)
4. `cardboard` (folded/torn corrugated pieces, wet/darkened box flaps, paperboard)
5. `glass` (clear, green, amber bottles/shards, including wet/reflective glass)
6. `food_organics` (kitchen scraps, peels, bread, wet organic waste)
7. `vegetation` (leaves, grass clippings, branches)
8. `other_hard_negative` (coated paper cups, laminated snack wrappers, flexible non-fabric bands)

### 3.2 Mandatory Environmental & Acquisition Diversity

Every collection site batch must record metadata covering variation across:
- **Collection sites:** `>= 6` physically distinct locations/sources (minimum `4` dev sites + `2–3` held-out external test sites; never residential/office single table only).
- **Backgrounds:** conveyor belts, concrete/asphalt, sorting bins, grass/soil, wooden/metal tables, mixed waste piles.
- **Camera devices:** `>= 3` distinct sensors (mobile phones, overhead conveyor/webcam rigs, handheld cameras) with varied focal lengths and compression.
- **Lighting:** daylight outdoor, overcast shade, indoor fluorescent/LED, harsh directional glare, low-light shadow.
- **Distance & framing:** close-up texture crops, standard tabletop single-item, wide bin/pile context, partial framing.
- **Occlusion & condition:** dry, wet/soaked, soiled/muddy, folded, crumpled/balled up, torn, partially occluded by neighboring non-textile items.

### 3.3 Recommended Minimum Image Counts

| Split Role | `textile` Positives | `non_textile` Negatives | Subtotal | Rationale |
| --- | ---: | ---: | ---: | --- |
| **Development Train + Validation** (`>= 4` sites) | **`600–800`** (`>= 75` per textile subtype) | **`1,200–1,600`** (incl. `>= 600` hard negatives across crumpled paper, plastic film/bags, foil, cardboard + ID/OOD controls) | **`1,800–2,400`** | Prevents linear/MLP head from overfitting single backgrounds across 768-D embeddings; ensures sufficient per-subtype and per-site representation for group-CV tuning. |
| **External Held-Out Test** (`>= 2–3` unseen sites) | **`300+`** (`>= 30` per textile subtype) | **`600+`** (`>= 100` each for 5 known materials w/ hard negatives + `>= 100` non-textile OOD) | **`900+`** | Gives `<= +/-3–5%` binomial 95% CI width on recall and per-material FPR across completely unseen facilities. |
| **Total Minimum Collection** (`>= 6–8` sites) | **`>= 900–1,100`** | **`>= 1,800–2,200`** | **`>= 2,700–3,300`** | Minimum defensible benchmark size before claiming out-of-facility textile generalization. |

*(Optional ablation: RealWaste `train_features.pt` + `validation_features.pt` non-textile features may be added as supplementary negatives ONLY in a controlled ablation and NEVER at the expense of external multi-site negatives.)*

### 3.4 CSV Annotation Schema Specification (`training/TEXTILE_DATASET_SCHEMA.csv`)

The annotation template at [TEXTILE_DATASET_SCHEMA.csv](TEXTILE_DATASET_SCHEMA.csv) defines **9 exact required columns** (initially header-only; zero fabricated rows):

| Column | Required Type | Allowed Values / Format | Validation Rule |
| --- | --- | --- | --- |
| `image_path` | `str` | Relative POSIX-style path from dataset root | Non-empty, unique, file must exist & decode via `load_rgb_image`. |
| `binary_label` | `enum` | `textile`, `non_textile`, `ambiguous_review` | Non-empty allowed value only. `ambiguous_review` excluded from primary supervised loss. |
| `material_subtype` | `enum` | One of the 8 textile subtypes, 8 non-textile subtypes, or `composite_ambiguous` | Must belong to the subtype family matching `binary_label`. |
| `collection_site` | `str` | Canonical site identifier (e.g., `site_mrf_a`, `site_campus_b`) | Non-empty; primary grouping key for external test isolation. |
| `background_type` | `enum` | `concrete`, `conveyor_belt`, `sorting_bin`, `soil_grass`, `wood_table`, `mixed_pile`, `other` | Non-empty allowed category. |
| `lighting` | `enum` | `daylight`, `overcast`, `indoor_led`, `indoor_fluorescent`, `low_light_shadow`, `mixed_glare` | Non-empty allowed category. |
| `is_mixed` | `bool` | `true`, `false` | Case-insensitive boolean string; `true` triggers Section 2.2 dual-review rule. |
| `annotation_status` | `enum` | `verified`, `ambiguous_review`, `excluded_corrupt` | Only `verified` rows enter primary train/val/test evaluation; `ambiguous_review` allowed only with `binary_label = ambiguous_review` or adjudicated log. |
| `annotator_id` | `str` | Anonymized contributor ID (e.g., `ann_01`, `ann_dual_01_02`) | Non-empty; must record dual IDs when `is_mixed = true` and `annotation_status = verified`. |

---

## 4. Leakage-Safe Splitting & Evaluation Protocol

1. **Site-Level External Holdout (Hard Boundary):**
   - Partition `collection_site` values **first**. Sites assigned to `external_test` (`>= 2–3` sites) **never** appear in `train` or `validation`.
2. **Group-Aware Development Split (`train` vs `validation`):**
   - Within the remaining `>= 4` development sites, group images by **(a)** `collection_site` (preferring leave-site-out or `StratifiedGroupKFold` across sites/capture sessions) **and (b)** perceptual-hash (`pHash`, Hamming distance `<= 6`) / filename session clusters.
   - All burst shots, crops, or near-duplicates from the same capture session must reside strictly in a single split (`train` OR `validation`).
3. **Zero RealWaste OOD / Held-Out Contamination:**
   - Normalized absolute paths and perceptual hashes must have **zero** overlap with RealWaste's `500` held-out ID test images (`evaluation/results/five_class_predictions.csv`), `7` quarantined duplicates, `582` OOD calibration images, or `583` untouched OOD evaluation images (`evaluation/results/ood_detection/ood_evaluation_manifest.csv`).
   - Existing RealWaste `ood_evaluation_manifest.csv` (`159` Textile Trash images) is **strictly prohibited** from being reported as independent external generalization evidence (all RealWaste photos share the same Whyte's Gully concrete floor). RealWaste OOD may only be reported explicitly as a historical single-facility diagnostic check if kept untouched during development.

---

## 5. Candidate Model Architectures (Frozen 768-D SigLIP Embeddings)

All candidates operate on the **already extracted** `768-D` mean-pooled embedding (`z = torch.mean(vision_model(x).last_hidden_state, dim=1)`) so the vision backbone stays frozen (`92,884,224` params) and shared with `FiveClassWasteHead`.

| Candidate Model | Architecture | Trainable Params | Key Hyperparameters / Regularization | Complexity & Bias-Variance Tradeoff |
| --- | --- | ---: | --- | --- |
| **Model 1: Logistic Regression** | L2-regularized `LogisticRegression` on `L2`-normalized or standardized `[B, 768]` features | `769` | `C in {0.01, 0.1, 1.0, 10.0}`, `class_weight="balanced"`, `max_iter=1000`, L-BFGS | Lowest variance, deterministic convex optimum, instant CPU fit (`< 1 s`). Preferred if performance matches nonlinear heads. |
| **Model 2: Linear Classifier (`PyTorch`)** | `LayerNorm(768) -> Dropout(0.25) -> Linear(768, 1)` | `2,305` | `AdamW` (`lr=5e-4`, `wd=1e-2`), `BCEWithLogitsLoss(pos_weight=...)`, cosine LR, early stopping (`patience=8`) | Aligns cleanly with `FiveClassWasteHead` LayerNorm+Dropout normalization & CPU `state_dict` checkpoint format. |
| **Model 3: Small Binary MLP** | `LayerNorm(768) -> Dropout(0.25) -> Linear(768, 64) -> GELU -> Dropout(0.25) -> Linear(64, 1)` | `49,281` *(hidden=64)* or `98,497` *(hidden=128)* | `AdamW` (`lr=5e-4`, `wd=1e-2`), `BCEWithLogitsLoss`, early stopping on validation PR-AUC / macro F1 | Captures nonlinear multimodal textile clusters (e.g., fabric vs. footwear vs. tarp), at higher risk of overfitting background artifacts. |

**Model Selection Principle:** Prefer the **simplest model (Model 1 Logistic Regression or Model 2 Linear Head)** unless Model 3 achieves a reproducible external-validation gain (`>= +0.02` worst-site F1 or `>= +2.0%` textile recall at `<= 5%` ID FPR across development CV folds). Keep `training/outputs/five_class_head/best_five_class_head.pt` unchanged.

---

## 6. Evaluation Metrics, Threshold Locking & Acceptance Criteria

### 6.1 Required Metrics (Reported on Validation & Locked External Test)

- **Overall Binary Classification:** Precision, Recall, F1 (`macro` & `textile` F1), AUROC, AUPR, and exact `2×2` confusion matrix (`[[TN, FP], [FN, TP]]`).
- **Safety / Contamination Metrics:**
  - **Textile False-Negative Rate (`FNR = FN / (TP + FN)`)** — directly comparable to the Phase 5 Step 2 `81.76%` baseline miss rate.
  - **Per-Known-Material False-Positive Rate (`FPR_c`)** computed separately on `cardboard`, `glass`, `metal`, `paper`, and `plastic` (especially hard negatives like crumpled paper and plastic bags/film), plus FPR on non-textile OOD (`food_organics`, `vegetation`).
- **Generalization Robustness:** **Per-site** Precision, Recall, F1, AUROC, and **worst-site Textile Recall / ID FPR** across all external test sites.
- **CPU Runtime & Footprint:** Mean & median CPU inference latency (`ms/img` incremental head overhead + full end-to-end SigLIP+heads latency with `batch_size=2`, `4` threads) and Peak Process RSS (`MB`).

### 6.2 Threshold Locking Protocol & Acceptance Gates

- **Validation-Only Thresholding:** Select the operating threshold `tau_textile` strictly on validation sites (e.g., smallest threshold achieving `>= 90–95%` textile recall while maintaining `<= 5.0%` FPR across known recyclable materials, or maximizing F1/Youden index per facility cost curve). Lock `tau_textile` in a read-only JSON artifact before touching `external_test`.
- **Proposed External Acceptance Criteria (Must Pass on Unseen Sites):**
  - Textile Recall `>= 85.0%` (`FNR <= 15.0%`, vs. `18.24%` recall / `81.76%` FNR under unsupervised `Mahalanobis + Energy`).
  - False-Positive Rate on each of the 5 known ID material classes `<= 5.0%` overall and `<= 8.0%` on hard-negative `paper` / `plastic` subsets.
  - No single unseen `collection_site` drops below `75.0%` textile recall or exceeds `10.0%` ID FPR.
  - Additional CPU latency `<= +2.0 ms/img` over shared 768-D SigLIP feature extraction; Peak Process RSS stays `< 1.0 GB` (baseline Phase 5 CPU eval: `860.93 MB`).

---

## 7. Proposed Tri-State Integration Policy (Design Only — Not Implemented)

To protect the validated 5-class classifier (`86.80%` held-out ID accuracy) without forcing closed-set predictions on textiles or composites, future deployment integration is designed as a **three-state routing policy** reusing one frozen SigLIP forward pass:

```text
Input Image (224x224)
  -> Frozen SigLIP Backbone -> 768-D embedding z
  +--> FiveClassWasteHead(z) -> 5-class probs p, Energy E, Mahalanobis M
  +--> BinaryTextileHead(z)  -> p_textile = sigmoid(logit_textile)
```

| Policy State | Routing Condition *(Thresholded Strictly on Validation Splits)* | Action / Output |
| --- | --- | --- |
| **1. `known_material` (Auto-Accept ID)** | `p_textile <= tau_tex_low` **AND** `(Mahalanobis + Energy) <= tau_ood_low` | Accept `argmax(FiveClassWasteHead)` (`cardboard`, `glass`, `metal`, `paper`, or `plastic`). |
| **2. `possible_textile_or_ood` (Reject / Divert)** | `p_textile > tau_tex_high` **OR** `(Mahalanobis + Energy) > tau_ood_high` | Reject from 5-class recycling stream; tag as `ood_textile` (when `p_textile > tau_tex_high`) or `ood_other` (`Food Organics` / `Vegetation` / unknown). |
| **3. `uncertain_or_mixed` (Manual Review Queue)** | Borderline zone between `low` and `high` gates, **OR** strong conflict (`p_textile` near boundary despite high 5-class softmax confidence on `paper`/`plastic`/`metal`) | Defer to `manual_review` state rather than forcing a confident wrong bin assignment. |

*Note: Integration remains strictly unimplemented until independent multi-site textile data is collected, trained, and validated against Section 6 criteria.*

---

## 8. CPU Feasibility Estimate (Grounded in Measured Hardware)

Based strictly on measured SmartWaste AI CPU benchmarks ([CPU_TRAINING_PLAN.md](CPU_TRAINING_PLAN.md) & Phase 5 Step 2 evaluation logs):
- **System Baseline:** Intel CPU (`CUDA: False`), `15.65 GB` total RAM (`~2.02 GB` free RAM during training planning), `batch_size = 2`, `4` CPU threads.
- **Measured Backbone Inference:** Median `309.16–391.39 ms/img` (`860.93 MB` peak RSS in Phase 5 Step 2 evaluation).
- **Estimated Feature Extraction Cost (`~2,700` new images at `batch_size = 2`):** One-time CPU pass `~15–20 minutes` (`< 900 MB` RSS), producing `< 10 MB` cached `float32` embeddings (`2,700 × 768 × 4 bytes = 8.29 MB`).
- **Head Training Cost:** Logistic Regression fits in `< 2 s`; Linear Head / 64-unit MLP for `50` epochs on cached embeddings runs in `< 10 s` and `< 50 MB` additional RAM.
- **Production Scoring Overhead:** Reusing the already-extracted `768-D` SigLIP embedding adds `< 0.5–1.0 ms/img` (`< 0.3%` of backbone inference time) and `< 1 MB` RAM for head weights.
