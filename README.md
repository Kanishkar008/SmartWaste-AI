# SmartWaste AI (Public Source-Code Release)

Closed-set five-class recyclable waste classification application built around a frozen SigLIP vision backbone ([`introvoyz045/Trash-Net`](https://huggingface.co/introvoyz045/Trash-Net) / `google/siglip2-base-patch16-224`), a PyTorch MLP classification head (`FiveClassWasteHead`), a FastAPI inference service (`api/`), and a React + TypeScript + Vite web interface (`frontend/`).

> **Important Release & Runtime Notice — Five-Class Checkpoint Not Included:**  
> This repository is a **source-code-only public release**. Root [`LICENSE`](LICENSE) contains the standard unmodified Apache-2.0 text and applies **strictly to the original SmartWaste AI source code, tests, scripts, configuration, and original documentation** — it does **not** grant rights to or override third-party licenses for `introvoyz045/Trash-Net`, `google/siglip2-base-patch16-224`, `garythung/trashnet`, UCI `RealWaste`, or excluded/held dataset-linked artifacts (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).  
> The trained five-class head checkpoint (`training/outputs/five_class_head/best_five_class_head.pt`), raw `RealWaste` dataset images, extracted `.pt` feature caches, `RealWaste`-derived thumbnail gallery images, and per-image `RealWaste` manifests/prediction CSVs are **intentionally excluded/held** pending clarification of `RealWaste`'s conflicting license terms (`CC BY-NC-SA 4.0` vs. `CC BY 4.0`).  
> **The five-class inference API and web prediction workflow are NOT immediately runnable from a fresh clone** until you generate or provide a compatible checkpoint at `training/outputs/five_class_head/best_five_class_head.pt`. Without that checkpoint, the FastAPI service starts in degraded `503 Service Unavailable` state (`model_loaded: false`) rather than falling back to the legacy 6-class baseline.

> **Scope & Benchmark Limitations Notice:**  
> When paired with a trained checkpoint, the application classifies **five closed-set material categories only** (`cardboard`, `glass`, `metal`, `paper`, `plastic`). Unknown, mixed, and unsupported materials (such as textiles, organics, and vegetation) are not rejected and will be forced into one of those five labels. Reported benchmark numbers reflect a held-out split from a single landfill facility (`RealWaste`) and **must not be treated as production readiness or multi-site generalization**.

---

## 1. Release Contents vs. Excluded Artifacts

| Component | Included in Public Git Release | Notes |
| --- | :---: | --- |
| Original Python ML, API, training, evaluation & test code | Yes | Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). |
| React + TypeScript + Vite frontend source & Vitest suite | Yes | Licensed under **Apache-2.0**; dependencies installed via `npm ci`. |
| Aggregate benchmark CSV metrics, charts, & summary reports | Yes | Summary metrics/plots only under `evaluation/results/` (`evaluation/results/release_sanitized/` for sanitized reports & thresholds). |
| Pretrained SigLIP backbone weights (`introvoyz045/Trash-Net`) | No (fetched at runtime) | Hosted on Hugging Face Hub (`Apache-2.0`); downloaded on first load. |
| **Five-class head weights (`best_five_class_head.pt`)** | **No (Excluded)** | RealWaste-derived checkpoint omitted pending license clarification. |
| **Raw `RealWaste` dataset & feature caches (`data/`, `training/cache/`)** | **No (Excluded)** | Users must obtain `RealWaste` separately under upstream terms. |
| **Dataset thumbnail galleries (`*_gallery.png`)** | **No (Excluded)** | `five_categories_audit_gallery.png`, `misclassified_gallery.png`, `textile_error_gallery.png`, `miscellaneous_trash_audit_gallery.png` omitted. |
| **Per-image CSVs, split manifests, locked thresholds & sample-filename audit reports** | **No (Held/Excluded)** | `*predictions.csv`, `*manifest.csv`, `duplicate_audit.csv`, `misclassified_images.csv`, `miscellaneous_trash_manual_audit.csv`, `textile_prediction_analysis.csv`, `locked_thresholds.json`, `dataset_readiness_report.txt`, `label_mapping_audit.txt`, `misclassification_analysis.txt`, `textile_investigation_report.txt` omitted pending clarification. |

---

## 2. Obtaining or Generating the Five-Class Checkpoint

Before live five-class predictions will work in `utils/five_class_prediction.py` or `api/main.py`, `training/outputs/five_class_head/best_five_class_head.pt` must be generated locally or supplied from compatible weights.

### Option A — Reproduce Training Locally from UCI RealWaste (CPU Pipeline)

1. **Review dataset license & download RealWaste manually:**
   - Official UCI page: [`https://archive.ics.uci.edu/dataset/908/realwaste`](https://archive.ics.uci.edu/dataset/908/realwaste) (DOI: [`https://doi.org/10.24432/C5SS4G`](https://doi.org/10.24432/C5SS4G))
   - Verify your intended usage complies with the authors' stated `CC BY-NC-SA 4.0` terms (`realwaste-main/README.md`) vs. UCI's `CC BY 4.0` listing before downloading.
2. **Extract images** so category folders sit at:
   `data/realwaste/realwaste-main/RealWaste/{Cardboard,Food Organics,Glass,Metal,Miscellaneous Trash,Paper,Plastic,Textile Trash,Vegetation}/`
3. **Install full development/training dependencies:**
   ```bash
   pip install -r requirements-dev.txt
   ```
4. **Regenerate local evaluation baseline & duplicate-isolated split manifests:**
   ```bash
   python -m evaluation.evaluate --dataset-dir data/realwaste
   python -m evaluation.corrected_baseline
   python -m evaluation.readiness_audit --dataset-dir data/realwaste
   ```
   *(Creates local `predictions.csv`, `five_class_predictions.csv`, `train_manifest.csv`, and `validation_manifest.csv` under `evaluation/results/`.)*
5. **Extract frozen `768-D` SigLIP embeddings** (fetches `introvoyz045/Trash-Net` from Hugging Face Hub on first run) and verify isolation:
   ```bash
   python -m training.extract_features
   python -m training.verify_feature_cache
   ```
6. **Train the five-class MLP head on CPU** and write the checkpoint to the API's default path:
   ```bash
   python -m training.train_head \
     --checkpoint-dir training/outputs/five_class_head \
     --output-dir training/outputs/five_class_head
   ```
   This saves `training/outputs/five_class_head/best_five_class_head.pt` (~`0.39 MB`).

### Option B — Supply a Compatible External Checkpoint

Place a PyTorch checkpoint at `training/outputs/five_class_head/best_five_class_head.pt` satisfying the strict validator in [`utils/five_class_prediction.py`](utils/five_class_prediction.py):
- `head_config`: `{"input_dim": 768, "hidden_dim": 128, "num_classes": 5, "dropout": 0.25}` (for `FiveClassWasteHead`)
- `head_state_dict`: matching `FiveClassWasteHead` weights (`LayerNorm(768) -> Dropout(0.25) -> Linear(768, 128) -> GELU() -> Dropout(0.25) -> Linear(128, 5)`)
- `id2label`: `{0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic"}` and inverse `label2id`
- `pooling`: `"mean_last_hidden_state"` and `backbone_model_id`: `"introvoyz045/Trash-Net"`

### What Runs Immediately Without a Five-Class Checkpoint
- Automated source-code test suites (`pytest` unit/schema/API tests using in-memory/synthetic heads, plus `frontend/` Vitest & Vite build checks)
- Frontend development server UI (`npm run dev`, showing connection/model-unavailable state when the backend has no checkpoint)
- Legacy Phase 1 zero-shot 6-class baseline CLI (`python main.py --image path/to/image.jpg`), which downloads only `introvoyz045/Trash-Net` from Hugging Face Hub (`54.20%` accuracy on RealWaste 5-class materials; kept for baseline comparison only)

---

## 3. Architecture & Five-Class Pipeline Overview

```text
+-----------------------------------+        HTTP (CORS scoped to dev origin)
|  React + TypeScript + Vite UI     | <------------------------------------+
|  - Drag & Drop / File Upload      |                                      |
|  - Closed-Set Warning Banner      |      POST /predict (multipart image)  |
|  - 5 Horizontal Probability Bars  | ------------------------------------>+
+-----------------------------------+                                      |
                                                                           v
                                                          +----------------------------------+
                                                          |  FastAPI Backend (api/main.py)   |
                                                          |  - <= 10 MB chunked size guard   |
                                                          |  - Extension/MIME/PIL checks     |
                                                          |  - Single-load lifespan state    |
                                                          |  - Returns 503 if ckpt missing   |
                                                          +----------------------------------+
                                                                           |
                                                                           v
                                                          +----------------------------------+
                                                          |  Five-Class Inference Pipeline   |
                                                          |  (utils/five_class_prediction.py)|
                                                          |  1. Preprocess (224x224 RGB)     |
                                                          |  2. Frozen SigLIP vision_model   |
                                                          |  3. Mean pool -> (1, 768)        |
                                                          |  4. FiveClassWasteHead -> (1, 5) |
                                                          |  5. Softmax over 5 classes       |
                                                          +----------------------------------+
```

- **Supported Material Categories (5):** `cardboard`, `glass`, `metal`, `paper`, `plastic`
- **Pretrained Vision Backbone:** `introvoyz045/Trash-Net` (fine-tuned from `google/siglip2-base-patch16-224`, `92,884,224` frozen backbone parameters; ignores `pooler_output` and original 6-class head)
- **Feature Extraction:** Mean-pooled `last_hidden_state` across `196` patch tokens (`768-D`) from `224 × 224` RGB normalized inputs (`mean=0.5`, `std=0.5`)
- **Classifier Head (`100,613` trainable parameters):** `LayerNorm(768) -> Dropout(0.25) -> Linear(768, 128) -> GELU() -> Dropout(0.25) -> Linear(128, 5)`

---

## 4. Documented Benchmark Results & Limitations

*(Historical experimental results recorded before omitting the RealWaste-derived checkpoint from this public release; full CSVs and reports are under `evaluation/results/`.)*

### Held-Out Five-Class Test Results (`500` RealWaste Images, `100` per Class)

Following group-aware duplicate isolation (`2,067` training / `518` validation / `500` isolated test images, best checkpoint at epoch `29/37`):

| Metric / Class | Untuned 6-Class Baseline | Trained 5-Class Head | Change | Notes |
| --- | ---: | ---: | ---: | --- |
| **Test Accuracy** | `54.20%` | **`86.80%`** (`434/500`) | `+32.60 pp` | Single-facility held-out split |
| **Macro F1** | `0.5449` | **`0.8674`** | `+0.3225` | Balanced `support=100` per class |
| **Macro Precision / Recall** | `0.5833` / `0.5420` | **`0.8673` / `0.8680`** | — | `training_report.txt` validation Macro F1: `0.8425` |
| `cardboard` (`n=100`) | Recall `35.00%` | P=`0.8586`, R=`0.8500`, F1=`0.8543` | `+50.00 pp` | Previously biased toward `paper` |
| `glass` (`n=100`) | Recall `54.00%` | P=`0.9412`, R=`0.9600`, F1=`0.9505` | `+42.00 pp` | Strongest held-out class |
| `metal` (`n=100`) | Recall `82.00%` | P=`0.8812`, R=`0.8900`, F1=`0.8856` | `+7.00 pp` | — |
| `paper` (`n=100`) | Recall `64.00%` | P=`0.8365`, R=`0.8700`, F1=`0.8529` | `+23.00 pp` | `9%` mutual confusion with cardboard |
| `plastic` (`n=100`) | Recall `36.00%` | P=`0.8191`, R=`0.7700`, F1=`0.7938` | `+41.00 pp` | Hardest supported material class |

### Out-of-Distribution (OOD) & Textile Rejection Limitations

Offline Phase 5 experiments (`582` OOD calibration + `583` untouched OOD evaluation images from RealWaste's `Food Organics`, `Textile Trash`, and `Vegetation`) showed that unsupervised OOD detectors are **not ready for production deployment**:
- **Best Offline Experimental Score (`Mahalanobis + Energy`, locked threshold `1.122906` at 95% target val ID retention):**
  - Final Test ID Retention: `95.60%` (`FRR = 4.40%`)
  - Combined OOD Rejection: `62.61%` (`False Acceptance = 37.39%`, AUROC `0.9076`)
  - `Vegetation` Rejection: `85.32%` | `Food Organics` Rejection: `72.82%`
  - **`Textile Trash` Rejection: `18.24%` (`81.76%` False Acceptance Rate)**
- **Root Cause & Current Status:** Neither OOD detection nor dedicated textile detection is integrated into `api/` or `frontend/`. As documented in the Phase 5 Step 3 diagnostic analysis (`evaluation/results/ood_detection/textile_investigation_report.txt`, excluded from the public repo and regenerable locally from RealWaste), `44.03%` of calibration textiles are misclassified as `paper` (`23.90%` `metal`, `22.64%` `plastic`) on identical concrete facility backgrounds. A proposed multi-site binary textile experiment design is documented in [training/TEXTILE_DETECTOR_EXPERIMENT_PLAN.md](training/TEXTILE_DETECTOR_EXPERIMENT_PLAN.md).

### Key Generalization Limitations
- **Closed-Set Only:** Unsupported items (textiles, organics, vegetation, electronics, composites) are always mapped to one of the five supported labels; softmax confidence does not measure open-world uncertainty.
- **Single-Facility Evaluation:** All RealWaste images originate from one landfill site (`Whyte's Gully`, Australia) with uniform concrete background and lighting; cross-facility domain shift has not been tested.

---

## 5. Backend & Frontend Startup (Once a Checkpoint Is Present)

### Backend API Setup (Python 3.11+ Recommended)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **With `training/outputs/five_class_head/best_five_class_head.pt` present:** `GET /health` returns `200 OK` (`model_loaded: true`) and `POST /predict` accepts `.jpg/.jpeg/.png/.webp/.bmp/.tiff/.tif` uploads up to `10 MB`, returning `predicted_category`, `confidence`, all five `class_probabilities`, `inference_time_ms`, `model_identifier`, and `closed_set_disclaimer`.
- **Without the checkpoint:** `GET /health` and `POST /predict` return `503 Service Unavailable` with sanitized `MODEL_UNAVAILABLE` errors rather than falling back to the legacy 6-class model.

### Frontend UI Setup (Node.js & npm)

```bash
cd frontend
cp .env.example .env
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Ensure `VITE_API_BASE_URL` in `frontend/.env` points to the backend URL (`http://127.0.0.1:8000`).

---

## 6. Running Tests (Works Without Dataset or Checkpoint)

Install dev/test dependencies:

```bash
pip install -r requirements-dev.txt
```

Run Python tests (uses in-memory/synthetic checkpoints cleanly when `best_five_class_head.pt` or `data/realwaste/` are absent; skips only real-checkpoint / real-dataset / CUDA tests automatically):

```bash
pytest test_model.py test_five_class_inference.py api/tests/ training/ evaluation/ -v
```

*(If running completely offline with an already-populated Hugging Face cache containing `introvoyz045/Trash-Net`, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.)*

Run frontend unit tests and TypeScript/Vite build verification:

```bash
cd frontend
npm ci
npm test
npm run build
```

---

## 7. Repository Structure

```text
SmartWaste AI/
├── .gitignore                          # Excludes datasets, caches, .pt checkpoints, galleries & per-image CSVs
├── LICENSE                             # Unmodified Apache-2.0 license text (scoped to original code only)
├── THIRD_PARTY_NOTICES.md              # Explicit license scope, upstream attributions & RealWaste caveats
├── README.md
├── requirements.txt                    # Runtime API + 5-class/CLI dependencies
├── requirements-dev.txt                # Runtime + pytest, httpx, scikit-learn, matplotlib, tqdm
├── config.py                           # Phase 1 base model ID & image extension constants
├── main.py                             # Legacy Phase 1 6-class CLI entrypoint
├── model.py                            # Hugging Face SigLIP config/model loader & CPU/CUDA cache
├── test_model.py                       # Legacy Phase 1 6-class pytest suite
├── test_five_class_inference.py        # Phase 6 5-class inference pytest suite
├── utils/
│   ├── preprocessing.py                # Shared RGB loading, EXIF transpose & processor wrapper
│   ├── prediction.py                   # Legacy Phase 1 6-class prediction path
│   └── five_class_prediction.py        # Standalone 5-class inference pipeline
├── api/
│   ├── config.py                       # API constants, CORS allowlist, 10 MB upload limit
│   ├── schemas.py                      # Pydantic Health / Prediction / Error schemas
│   ├── main.py                         # FastAPI app, startup lifecycle & endpoints
│   └── tests/test_api.py               # FastAPI TestClient integration tests
├── frontend/
│   ├── .env.example
│   ├── index.html, package.json, package-lock.json, tsconfig.json, vite.config.ts
│   └── src/                            # React UI, Fetch API client, Vitest tests & styles
├── training/
│   ├── classifier_head.py              # FiveClassWasteHead module definition
│   ├── extract_features.py             # CPU frozen SigLIP 768-D feature extraction
│   ├── train_head.py                   # CPU head training & macro-F1 checkpointing
│   ├── verify_feature_cache.py         # Cache & leakage verification checks
│   ├── outputs/five_class_head/        # Class mapping, training curves & metrics (.pt excluded)
│   └── ...                             # Plans, textile schema, and pytest suites
├── evaluation/
│   ├── *.py & test_*.py                # Baseline, error analysis, final test & OOD audit scripts
│   └── results/                        # Quantitative CSVs, chart PNGs & release_sanitized/ files
└── deployment/                         # Phase 6 audits, verification & release reports
```

---

## 8. Licensing, Citation & Attribution

### Source Code License & Explicit Scope
The complete, unmodified Apache License, Version 2.0 text in [`LICENSE`](LICENSE) applies **solely to the original SmartWaste AI source code, scripts, configuration files, test suites, and original project documentation** in this repository. It does **not** cover third-party models (`introvoyz045/Trash-Net`, `prithivMLmods/Trash-Net`, `google/siglip2-base-patch16-224`), external datasets (`garythung/trashnet`, UCI `RealWaste`), excluded RealWaste-derived weights/thumbnail galleries (`best_five_class_head.pt`, feature caches, `*_gallery.png`), or held RealWaste-linked CSVs/manifests/reports (`*predictions.csv`, `*manifest.csv`, `duplicate_audit.csv`, `misclassified_images.csv`, `miscellaneous_trash_manual_audit.csv`, `textile_prediction_analysis.csv`, `locked_thresholds.json`, `dataset_readiness_report.txt`, `label_mapping_audit.txt`, `misclassification_analysis.txt`, `textile_investigation_report.txt`), which remain excluded/held pending dataset license clarification. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full details.

### RealWaste Dataset Citation & License Caveat
If you download RealWaste separately to reproduce experiments or generate a checkpoint, cite the creators and comply with upstream licensing terms (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the discrepancy between UCI's `CC BY 4.0` listing and `realwaste-main/README.md`'s **`CC BY-NC-SA 4.0`** NonCommercial-ShareAlike terms):

> Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. **Information**, 14(12), 633. DOI: [`https://doi.org/10.3390/info14120633`](https://doi.org/10.3390/info14120633)  
> UCI Machine Learning Repository (`Dataset 908`): [`https://archive.ics.uci.edu/dataset/908/realwaste`](https://archive.ics.uci.edu/dataset/908/realwaste) (DOI: [`https://doi.org/10.24432/C5SS4G`](https://doi.org/10.24432/C5SS4G))

### Pretrained Models & Upstream Dataset Notices
- **Trash-Net:** [`introvoyz045/Trash-Net`](https://huggingface.co/introvoyz045/Trash-Net) / [`prithivMLmods/Trash-Net`](https://huggingface.co/prithivMLmods/Trash-Net) — declared `Apache-2.0`.
- **SigLIP 2 Base:** [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) — declared `Apache-2.0` (Tschannen et al., `arXiv:2502.14786`).
- **TrashNet (upstream dataset of Trash-Net):** [`garythung/trashnet`](https://github.com/garythung/trashnet) — `MIT` License (Gary Thung & Mindy Yang).
