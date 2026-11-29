# Third-Party Notices, License Scope & Upstream Attributions

## Scope & Exclusions Notice

The root [`LICENSE`](LICENSE) (Apache License, Version 2.0) applies **only** to the original SmartWaste AI source code, configuration files, test suites, scripts, and original project documentation authored in this repository.

Root `LICENSE` does **not** grant permissions for, modify, or supersede the license terms of any third-party pretrained models, upstream datasets, or excluded/held dataset-linked artifacts, including:
- `introvoyz045/Trash-Net` and `prithivMLmods/Trash-Net` (Hugging Face Hub)
- `google/siglip2-base-patch16-224` (Hugging Face Hub)
- `garythung/trashnet` (GitHub)
- UCI `RealWaste` (`Dataset 908`, University of Wollongong / Whyte's Gully Waste and Resource Recovery Centre)
- Excluded RealWaste-derived weights and thumbnail galleries (`best_five_class_head.pt`, feature caches, and `*_gallery.png` files)
- Held per-image RealWaste manifests, item-level audit CSVs, per-image prediction tables, locked threshold calibration parameters, and qualitative sample-filename audit reports omitted pending dataset licensing clarification.

**No third-party model weights, raw dataset images, RealWaste-derived checkpoints/photo montages, or held RealWaste-linked manifests, prediction CSVs, locked threshold configs, or sample-filename reports are redistributed in this public repository.** Users are solely responsible for reviewing and complying with upstream license terms before downloading any third-party models or datasets separately.

---

## 1. Pretrained Vision Models (Not Bundled; Downloaded on Demand)

### 1.1 `introvoyz045/Trash-Net` (and upstream `prithivMLmods/Trash-Net`)
- **Source:** [`https://huggingface.co/introvoyz045/Trash-Net`](https://huggingface.co/introvoyz045/Trash-Net) (documented as mirroring [`https://huggingface.co/prithivMLmods/Trash-Net`](https://huggingface.co/prithivMLmods/Trash-Net))
- **Declared License:** **Apache License 2.0** (`license: apache-2.0` in Hugging Face model card YAML metadata; no standalone `LICENSE` file is committed in the upstream repository).
- **Use & Modifications in SmartWaste AI:**
  - `config.py` specifies `MODEL_ID = "introvoyz045/Trash-Net"`.
  - In the five-class architecture (`training/extract_features.py`, `utils/five_class_prediction.py`), only the frozen SigLIP vision transformer (`model.vision_model`) and image processor (`AutoImageProcessor`) are used to extract `768-D` mean-pooled patch embeddings; the original 6-class linear head is discarded and replaced separately by `FiveClassWasteHead` (`training/classifier_head.py`).
  - The legacy Phase 1 six-class CLI path (`main.py`, `utils/prediction.py`) retains unmodified inference calls for baseline comparison only.
- **Notice:** Users who download `introvoyz045/Trash-Net` weights from Hugging Face Hub must preserve Apache-2.0 attribution and state any modifications made.

### 1.2 `google/siglip2-base-patch16-224`
- **Source:** [`https://huggingface.co/google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224)
- **Declared License:** **Apache License 2.0** (`license: apache-2.0` in Hugging Face model card YAML metadata; no standalone `LICENSE` file is committed in the upstream repository).
- **Provenance:** Upstream SigLIP 2 base vision-language encoder (`224 × 224`, patch size `16`, pretrained on WebLI) upon which `Trash-Net` was fine-tuned.
- **Academic Citation:**
  > Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., Parthasarathy, N., Evans, T., Beyer, L., Xia, Y., Mustafa, B., Hénaff, O., Harmsen, J., Steiner, A., & Zhai, X. (2025). *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*. arXiv:2502.14786 (`https://arxiv.org/abs/2502.14786`).

---

## 2. Upstream Datasets (Not Included in This Repository)

### 2.1 UCI `RealWaste` Dataset (`Dataset 908`)
- **Official UCI Repository URL:** [`https://archive.ics.uci.edu/dataset/908/realwaste`](https://archive.ics.uci.edu/dataset/908/realwaste)
- **Authors & Origin:** Sam Single, Saeid Iranmanesh, and Raad Raad (University of Wollongong; collected at Whyte's Gully Waste and Resource Recovery Centre, Wollongong City Council, Australia).
- **Academic Citations & DOIs:**
  > Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. **Information**, 14(12), 633.  
  > Paper DOI: [`https://doi.org/10.3390/info14120633`](https://doi.org/10.3390/info14120633)  
  > UCI Dataset DOI: [`https://doi.org/10.24432/C5SS4G`](https://doi.org/10.24432/C5SS4G)
- **Conflicting License Information (Unresolved Discrepancy):**
  - The creators' source archive `README.md` (`realwaste-main/README.md`) explicitly states: **`CC BY-NC-SA 4.0`** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International, attributed to Wollongong City Council / authors).
  - The UCI ML Repository catalog listing (`Dataset 908`) and the MDPI *Information* paper metadata list **`CC BY 4.0`** (Creative Commons Attribution 4.0 International).
  - Until the dataset authors provide written clarification confirming whether `CC BY 4.0` supersedes `CC BY-NC-SA 4.0`, the more restrictive **`CC BY-NC-SA 4.0`** (NonCommercial, ShareAlike) terms create commercial/ShareAlike uncertainty for RealWaste imagery and RealWaste-derived artifacts.
- **Excluded & Held RealWaste Artifacts (Omitted Pending Clarification):**
  Because of this unresolved licensing discrepancy:
  1. **Excluded RealWaste Images, Caches, Checkpoints & Thumbnails:** Raw RealWaste imagery/archives (`data/`, `data/realwaste/`, `data/realwaste.zip`), extracted `768-D` RealWaste feature caches/chunks (`training/cache/`, `training/pilot_cache/`), the trained five-class classifier checkpoint (`training/outputs/five_class_head/best_five_class_head.pt`), and evaluation photo galleries (`miscellaneous_trash_audit_gallery.png`, `five_categories_audit_gallery.png`, `misclassified_gallery.png`, `textile_error_gallery.png`) are **excluded** via `.gitignore`.
  2. **Held Per-Image Manifests, Similarity Audits, Prediction CSVs & Statistical/Sample Reports:** Dataset split manifests containing RealWaste filenames and per-image SHA-256 digests (`release_sanitized/train_manifest.csv`, `release_sanitized/validation_manifest.csv`, `ood_calibration_manifest.csv`, `ood_evaluation_manifest.csv`), pairwise duplicate-similarity rows (`release_sanitized/duplicate_audit.csv`), per-image prediction/audit tables (`predictions.csv`, `five_class_predictions.csv`, `ood_predictions.csv`, `misclassified_images.csv`, `miscellaneous_trash_manual_audit.csv`, `new_head_test_predictions.csv`, `new_head_ood_predictions.csv`, `textile_prediction_analysis.csv`), locked threshold calibration configs (`ood_detection/locked_thresholds.json`, `release_sanitized/locked_thresholds.json`), and prose diagnostic reports mentioning RealWaste filenames (`dataset_readiness_report.txt`, `label_mapping_audit.txt`, `misclassification_analysis.txt`, `ood_detection/textile_investigation_report.txt`) are **held/excluded** via `.gitignore` pending dataset licensing clarification.

### 2.2 `garythung/trashnet` (Upstream Training Dataset of `Trash-Net`)
- **Source:** [`https://github.com/garythung/trashnet`](https://github.com/garythung/trashnet)
- **Creators:** Gary Thung and Mindy Yang (Stanford University CS 229 project).
- **Declared License:** **MIT License** (copyright Gary Thung in the upstream repository `LICENSE`).
- **Relevance & Attribution Note:** `Trash-Net` (`introvoyz045/Trash-Net` / `prithivMLmods/Trash-Net`) was fine-tuned on `garythung/trashnet` (6 classes: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`). SmartWaste AI does **not** redistribute `garythung/trashnet` images; this notice is included to preserve full upstream provenance and MIT attribution context.

---

## 3. Open-Source Software Libraries

SmartWaste AI relies on open-source Python and JavaScript/TypeScript packages declared in `requirements.txt`, `requirements-dev.txt`, and `frontend/package.json` (including PyTorch, Hugging Face `transformers`, `huggingface_hub`, FastAPI, Pydantic, Uvicorn, Pillow, NumPy, pandas, scikit-learn, SciPy, Matplotlib, tqdm, pytest, httpx, React, Vite, TypeScript, and Vitest). Those packages are installed independently from PyPI / npm under their own respective open-source licenses.
