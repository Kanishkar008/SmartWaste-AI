# SmartWaste AI – Phase 4 Training Pipeline Documentation

> **Status:** Pipeline implemented and unit-tested. Full dataset feature extraction and training have **not** been executed yet.

---

## 1. Architecture Overview

- **Backbone:** `introvoyz045/Trash-Net` (`SiglipForImageClassification.vision_model`, `SiglipVisionTransformer`)
  - Input: `224 × 224` RGB images preprocessed by the official `AutoImageProcessor` (`SiglipImageProcessorFast`: resize `224×224`, rescale `1/255`, mean `0.5`, std `0.5`).
  - Backbone output: `last_hidden_state` of shape `(B, 196, 768)`.
  - Every parameter in `model.vision_model` (`92,884,224` parameters) is frozen (`requires_grad = False`) and kept in `.eval()` mode.
- **Trainable Five-Class Head (`training/classifier_head.py` -> `FiveClassWasteHead`):**
  ```text
  768-D mean-pooled embedding
    -> LayerNorm(768)
    -> Dropout(0.25)
    -> Linear(768, 128)
    -> GELU
    -> Dropout(0.25)
    -> Linear(128, 5)
  ```
  - Total trainable parameters: `100,613`.
  - Five output classes (exact fixed order):
    `0: cardboard`, `1: glass`, `2: metal`, `3: paper`, `4: plastic`.

---

## 2. Feature Extraction Method (`training/extract_features.py`)

1. Validates that `evaluation/results/train_manifest.csv` (`2,067` rows) and `evaluation/results/validation_manifest.csv` (`518` rows) are completely disjoint and share **zero** normalized paths with `evaluation/results/five_class_predictions.csv` (`500` held-out test images). Never opens or loads any held-out test image.
2. Runs batches of `batch_size = 2` (configurable up to `4`) inside `torch.inference_mode()`.
3. Extracts embeddings via:
   ```python
   outputs = vision_model(pixel_values=pixel_values)
   features = torch.mean(outputs.last_hidden_state, dim=1)  # (B, 768)
   ```
   - Does **not** use `pooler_output`.
   - Does **not** use the pretrained 6-class `model.classifier`.
4. Verifies feature shape `(B, 768)` and finiteness on every batch.

---

## 3. Cache Structure (`training/cache/`)

- **Incremental chunks:** `training/cache/train_chunks/chunk_XXXXX.pt` and `training/cache/validation_chunks/chunk_XXXXX.pt` written atomically via `.tmp` rename after each batch.
- **Consolidated caches:**
  - `training/cache/train_features.pt` + `training/cache/train_cache_metadata.json`
  - `training/cache/validation_features.pt` + `training/cache/validation_cache_metadata.json`
- Each `.pt` cache stores `features` (`float32`, `(N, 768)`), `labels` (`int64`, `(N,)`), `image_paths`, `absolute_paths`, `label_names`, `id2label`, `model_id`, `pooling`, `feature_dim=768`, and `split`.

---

## 4. Training Configuration & Evaluation Metrics (`training/train_head.py`)

- **Optimizer & Scheduler:** `AdamW` (`lr=5e-4`, `weight_decay=1e-2`), `CosineAnnealingLR` (`eta_min=1e-6`)
- **Loss:** `CrossEntropyLoss(label_smoothing=0.05)` with normalized inverse-frequency training class weights computed **only** if `max_class_count / min_class_count >= 1.5` (justified on RealWaste's `2.61×` training imbalance: `glass: 252` vs. `plastic: 657`).
- **Epochs & Early Stopping:** `max_epochs = 50`, `patience = 8`, `min_delta = 1e-4`, `seed = 42`, `batch_size = 64`.
- **Per-Epoch Validation Metrics:** `val_loss`, `val_accuracy`, `val_macro_precision`, `val_macro_recall`, `val_macro_f1`.
- **Outputs:**
  - Best checkpoint by `val_macro_f1`: `training/checkpoints/best_five_class_head.pt`
  - Class mapping: `training/checkpoints/class_mapping.json`
  - Epoch history CSV: `training/outputs/training_history.csv`
  - Curves plot: `training/outputs/training_curves.png`

---

## 5. Memory Safeguards

- PyTorch CPU threads default conservatively to `4` (`--num-threads`).
- Extraction batch size defaults to `2` (hard-capped at `4`).
- Images are opened one small batch at a time and explicitly closed (`img.close()` + `gc.collect()`), never preloading all images into RAM.
- `torch.inference_mode()` prevents retaining autograd graphs during extraction.
- Checks free physical RAM via `GlobalMemoryStatusEx` / `/proc/meminfo` and warns if available RAM is below `1.5 GB`.
- Existing caches and partial chunks are **never** deleted automatically.

---

## 6. How to Run (When Ready for Execution)

### Step A: Extract and cache train/validation features on CPU
```bash
python training/extract_features.py --batch-size 2 --num-threads 4
```

### How to resume an interrupted extraction
If extraction is interrupted mid-split, completed `chunk_XXXXX.pt` files remain safely on disk. Re-run with `--resume` to validate existing chunks and continue from the next unprocessed image:
```bash
python training/extract_features.py --batch-size 2 --num-threads 4 --resume
```

### Step B: Train the five-class head on cached features
```bash
python training/train_head.py --num-threads 4 --seed 42
```

### Unit Tests (Synthetic / Temporary Fixtures Only)
```bash
pytest training -v
```
