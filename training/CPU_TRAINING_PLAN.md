# SmartWaste AI – Phase 4, Step 2: CPU Training Feasibility & Plan

> **Status:** Architecture & Feasibility Audit Complete — **Training has NOT started.**  
> **Scope Notice:** This plan proposes a standalone Phase 4 training workflow. It does **not** modify `model.py`, `config.py`, `utils/preprocessing.py`, `utils/prediction.py`, or any Phase 1–3 evaluation artifacts, and has **not** accessed the 500 held-out test images.

---

## 1. Existing Architecture (`introvoyz045/Trash-Net`)

Verified directly from the loaded Hugging Face model and `transformers 5.1.0` source code:

- **Model Class:** `transformers.models.siglip.modeling_siglip.SiglipForImageClassification`
- **Config Class:** `transformers.models.siglip.configuration_siglip.SiglipConfig`
- **Vision Backbone (`model.vision_model`):** `SiglipVisionTransformer`
  - Input resolution: `224 × 224 × 3` (`patch_size = 16`, yielding `14 × 14 = 196` patch tokens)
  - Hidden dimension (`hidden_size`): `768`
  - Transformer depth (`num_hidden_layers`): `12` (`7,087,872` parameters per layer; `85,054,464` total in `encoder`)
  - Attention heads (`num_attention_heads`): `12`
  - FFN intermediate size (`intermediate_size`): `3,072`
  - `vision_model.embeddings`: `741,120` parameters
  - `vision_model.post_layernorm`: `1,536` parameters
  - `vision_model.head` (`SiglipMultiheadAttentionPoolingHead`): `7,087,104` parameters
- **Existing Classification Head (`model.classifier`):** `nn.Linear(in_features=768, out_features=6, bias=True)` (`4,614` parameters)
- **Parameter Counts:**
  - Total parameters: `92,888,838`
  - Trainable parameters (default upon `from_pretrained`): `92,888,838`
  - `vision_model` total: `92,884,224` (`85,797,120` excluding unused `vision_model.head`)
  - `classifier` head: `4,614`
- **Existing Output Classes (`num_labels = 6`):**
  `{0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}`
- **Image Processor (`AutoImageProcessor` -> `SiglipImageProcessorFast`):**
  - `do_resize = True` (`224 × 224`, bilinear `resample = 2`)
  - `do_rescale = True` (`1 / 255 ≈ 0.00392157`)
  - `do_normalize = True` (`image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]`)
  - Output tensor: `(batch_size, 3, 224, 224)` float32, `channels_first`

---

## 2. Verified Feature Extraction API & Proposed Model Architecture

### Verified Feature Extraction Mechanism

Inspecting `SiglipForImageClassification.forward()` in `transformers 5.1.0` confirmed that the classification model does **not** use `outputs.pooler_output` (from `vision_model.head`). Instead, it extracts the post-`post_layernorm` patch tokens and applies mean pooling over the patch sequence before calling `self.classifier`:

```python
with torch.inference_mode():
    vision_outputs = model.vision_model(pixel_values=pixel_values)
    # Shape: (batch_size, 196, 768) -> (batch_size, 768)
    embeddings = torch.mean(vision_outputs.last_hidden_state, dim=1)
```

Verification on a synthetic `(1, 3, 224, 224)` tensor confirmed `0.0` maximum absolute difference between `model(pixel_values).logits` and `model.classifier(torch.mean(vision_outputs.last_hidden_state, dim=1))` (whereas `pooler_output` differed by `5.1367`).

### Proposed 5-Class Architecture

Freeze `model.vision_model` (`requires_grad = False` on all `92,884,224` backbone parameters), discard the 6-class `model.classifier`, and attach a lightweight, regularized 5-class head receiving the 768-D mean-pooled embedding:

```text
Input Image (RGB)
  -> SiglipImageProcessorFast (224x224, rescale 1/255, mean=0.5, std=0.5)
  -> Frozen SiglipVisionTransformer (`model.vision_model`, torch.inference_mode)
  -> Mean Pool (`torch.mean(last_hidden_state, dim=1)`) -> [B, 768]
  -> Trainable 5-Class Head:
       LayerNorm(768)
       -> Dropout(0.25)
       -> Linear(768, 128)
       -> GELU()
       -> Dropout(0.25)
       -> Linear(128, 5)   -> 5 logits
```

- **Trainable head parameters:**
  - `LayerNorm(768)`: `1,536`
  - `Linear(768, 128)`: `98,432`
  - `Linear(128, 5)`: `645`
  - **Total trainable parameters:** `100,613` (`0.11%` of the 92.89M-parameter model)
- *(Note: A pure linear probe `LayerNorm(768) -> Dropout(0.2) -> Linear(768, 5)` has `5,381` trainable parameters and can serve as the simplest sanity baseline alongside the 128-unit bottleneck MLP.)*

---

## 3. Five-Class Label Mapping

The proposed head predicts strictly the five audited RealWaste material classes (excluding `trash` / `Miscellaneous Trash` and the 3 OOD categories):

```python
FIVE_CLASS_ID2LABEL = {
    0: "cardboard",
    1: "glass",
    2: "metal",
    3: "paper",
    4: "plastic",
}
```

Do **not** reuse or remap the existing 6-class `id2label` indices automatically; the new head is initialized with `num_labels = 5` and explicit `label2id` / `id2label`.

---

## 4. CPU Hardware Measurements & Strategy Comparison

### Measured Hardware & Environment
- **CPU:** `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (`16` logical cores; PyTorch default `12` threads)
- **System RAM:** `15.65 GB` total, **`2.02 GB` available** at audit time
- **Runtime:** `PyTorch 2.10.0+cpu`, `Transformers 5.1.0`, `CUDA available: False`
- **Measured RealWaste Inference Latency (CPU):** Mean `364.05 ms/img`, Median `309.16 ms/img` (from Phase 2 evaluation log)

### Strategy Comparison (With Theoretical Cost Estimates)

| Strategy | Trainable Params | Peak Training RAM *(Theoretical Est.)* | CPU Time *(Theoretical Est.)* | Overfitting Risk (`2,067` train imgs) | Verdict |
| --- | ---: | --- | --- | --- | --- |
| **A. Frozen Backbone + Cached Feature Extraction + 5-Class Head** | `100,613` (`~0.11%`) | **< 450 MB** during extraction; **< 50 MB** during head training (`7.94 MB` cached `2,585 × 768` float32 embeddings) | **~5–16 min** one-time feature extraction + **< 10 s** for 50 epochs of head training | **Low** (backbone representations preserved; strong regularization) | **Recommended First Experiment** |
| **B. Partial Fine-Tuning (Last 2 Encoder Blocks + `post_layernorm` + Head)** | `~14.28M` (`~15.4%`) | **~0.8–1.2 GB** (model `354 MB` + grads/AdamW `~171 MB` + activations) | **~25–45 min/epoch** (~4–7 hrs for 10 epochs) | **Moderate–High** (needs augmentation & careful LR) | Defer until Strategy A baseline ceiling is measured |
| **C. Full-Model Fine-Tuning** | `92,888,838` (`100%`) | **> 1.6–2.2+ GB** (weights `~354 MB` + grads `~354 MB` + AdamW `~709 MB` + all 12-layer activations) | **~45–90 min/epoch** (~7–15 hrs for 10 epochs) | **High** (severe overfitting & RAM paging/OOM risk under `2.02 GB` free RAM) | **Not Feasible / Unsafe** on current CPU + RAM |

---

## 5. Recommended Training Strategy & Hyperparameters

Adopt **Strategy A (Frozen-Backbone Feature Extraction + Regularized 5-Class Head)** as the first training experiment.

### Proposed Hyperparameters (Saved Separately in `training/proposed_config.py`)

- **Feature Extraction:**
  - `batch_size = 16` (safe for `2.02 GB` available RAM), `torch.inference_mode()`, `model.vision_model.eval()`
  - Cache extracted embeddings separately for `train_manifest.csv` (`2,067 × 768`) and `validation_manifest.csv` (`518 × 768`)
- **Head Training:**
  - Optimizer: `AdamW` (`lr = 5e-4`, `weight_decay = 1e-2`)
  - Loss: `CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)` using inverse-frequency class weights computed **strictly from `train_manifest.csv`** (`cardboard: 288`, `glass: 252`, `metal: 551`, `paper: 319`, `plastic: 657`) to counter the `plastic`/`metal` skew observed in Phase 3
  - Scheduler: `CosineAnnealingLR` (`T_max = 50`, `eta_min = 1e-6`)
  - Batch size: `64` (on cached 768-D embeddings)
  - Max epochs: `50`
  - Dropout: `0.25`

---

## 6. CPU Memory Considerations

- With **`2.02 GB` available RAM**, never hold full image batches (`524×524`) and full-model optimizer states simultaneously.
- During feature extraction, process `batch_size = 16` inside `torch.inference_mode()` and immediately detach to CPU float32 feature arrays (`2,585 × 768 × 4 bytes = 7.94 MB`).
- Release the `vision_model` from memory (or keep only the lightweight head) before running the 50-epoch head training loop.
- Use `num_workers = 0` on Windows CPU DataLoaders during lightweight feature extraction to avoid spawning multiple Python worker processes that each duplicate memory (~`200–400 MB` per worker).

---

## 7. Checkpoint Selection & Early Stopping

- **Primary Selection Metric:** **Validation Macro F1** (`sklearn.metrics.f1_score(..., average="macro")`) computed on all `518` validation samples at the end of every epoch.
  - Using macro F1 prevents majority classes (`plastic: 164`, `metal: 138`) from masking poor minority performance (`cardboard: 72`, `glass: 64`).
- **Checkpoint Saving:** Save the head `state_dict`, `label2id`, `id2label`, `seed`, and training config **only** when `val_macro_f1` strictly improves (`best_val_macro_f1 + 1e-4`).
- **Early Stopping:** `patience = 8` epochs without `val_macro_f1` improvement (`min_delta = 1e-4`).

---

## 8. Reproducibility

- Fixed seed `random_state = 42` across `random`, `numpy`, and `torch.manual_seed(42)`.
- Deterministic PyTorch behavior (`torch.use_deterministic_algorithms(True, warn_only=True)`).
- Pin exact training/validation inputs to `evaluation/results/train_manifest.csv` (`2,067` rows) and `evaluation/results/validation_manifest.csv` (`518` rows), where duplicate groups never cross splits.

---

## 9. Test-Set Protection Protocol

- **Strict Isolation:** The `500` held-out test images in `evaluation/results/five_class_predictions.csv` (and the `7` quarantined same-class test near-duplicates) are **excluded** from both `train_manifest.csv` and `validation_manifest.csv`.
- **No Test Access During Training/Tuning:** Feature extraction, class-weight calculation, hyperparameter selection, early stopping, and checkpoint selection may read **only** `train_manifest.csv` and `validation_manifest.csv`.
- **Runtime Assertion:** Before feature extraction starts, any future training script must assert zero normalized absolute-path overlap between `five_class_predictions.csv` and both `train_manifest.csv` and `validation_manifest.csv`.
- **Single Final Evaluation:** Only after the best checkpoint is frozen from validation macro F1 will the held-out `500`-image test set be evaluated once for post-training comparison against the `54.20%` accuracy / `0.5449` macro F1 baseline.
