# SmartWaste AI — Conservative Public Source-Code Release Report

**Release Mode:** Conservative source-code-only public release (Apache-2.0 for original source code; RealWaste images, caches, checkpoints, and photo galleries excluded).  
**Git State:** Unstaged, uncommitted, and unpushed (`master` branch unborn; 0 staged files; `origin` set to `https://github.com/Kanishkar008/SmartWaste-AI.git`).

---

## 1. Exclusions Enforced (`.gitignore`)

All restricted, dataset-derived, oversized, and regenerable local artifacts remain **preserved intact on disk** and are excluded from Git release tracking via [`.gitignore`](../.gitignore):

1. **Requested Public Exclusions:**
   - `training/outputs/five_class_head/best_five_class_head.pt` (plus `training/outputs/**/*.pt`)
   - `evaluation/results/five_categories_audit_gallery.png`
   - `evaluation/results/misclassified_gallery.png`
   - `evaluation/results/ood_detection/textile_error_gallery.png`
2. **Existing & Strengthened Dataset / Cache Exclusions:**
   - `data/`, `data/realwaste/`, `data/*.zip`, `data/*.tar`, `data/*.tar.gz`, `data/*.7z`
   - `training/cache/`, `training/pilot_cache/`
   - `evaluation/results/miscellaneous_trash_audit_gallery.png`
   - Host-path local artifacts (`evaluation/results/train_manifest.csv`, `validation_manifest.csv`, `duplicate_audit.csv`, `final_test/checkpoint_sha256.txt`, `final_test/final_test_report.txt`, `ood_detection/locked_thresholds.json`, `ood_detection_audit.txt`, `threshold_calibration_report.txt`, `final_ood_rejection_report.txt`), with sanitized copies under `evaluation/results/release_sanitized/`
   - `frontend/node_modules/`, `frontend/dist/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `.env.*` (keeping `frontend/.env.example`)

---

## 2. Candidate Release Surface Audit (`130` Files Including This Report)

### 2.1 Media & Checkpoint Inspection
- **Model Checkpoints (`.pt`, `.pth`, `.bin`, `.safetensors`, `.onnx`, `.ckpt`):** **0 files** in candidate list.
- **Image Files Remaining in Candidate List (`7` PNGs — All Verified Matplotlib Plots Only):**
  - `evaluation/results/confusion_matrix.png`
  - `evaluation/results/final_test/new_head_test_confusion_matrix.png`
  - `evaluation/results/five_class_confusion_matrix.png`
  - `evaluation/results/ood_detection/final_ood_rejection_confusion_matrix.png`
  - `evaluation/results/ood_detection/ood_vs_validation_distributions.png`
  - `evaluation/results/prediction_distribution.png`
  - `training/outputs/five_class_head/training_curves.png`
- **Dataset-Metadata Notice (Text/CSV/JSON Reports):** Sanitized split manifests (`evaluation/results/release_sanitized/train_manifest.csv`, `validation_manifest.csv`, `duplicate_audit.csv`), `ood_calibration_manifest.csv`, `ood_evaluation_manifest.csv`, and quantitative metric/prediction CSVs remain included. These files contain relative RealWaste filenames, SHA-256 hashes, and numerical evaluation predictions/thresholds—**zero image pixel data, zero base64 blobs, and zero neural network weights**.

### 2.2 Secret & Personal-Path Scan
- Scanned all non-binary candidate files for Windows/POSIX user home paths (`C:\Users`, `C:/Users`, `/Users/`), tokens, API keys, and private keys (`ghp_`, `hf_...`, `AKIA...`, `sk-...`, `BEGIN ... PRIVATE KEY`).
- **Host Filesystem Paths Found:** **0 files**. (Four `file:///c:/Users/...` links discovered in `deployment/PRE_PUSH_VERIFICATION_REPORT.md` during preparation were replaced with repo-relative links.)
- **Actual Secrets Found:** **0 secrets** (the single regex hit in `deployment/GITHUB_REPOSITORY_AUDIT.md:62` is a literal sentence documenting `0` matches).

---

## 3. Licensing, Notices & Documentation Updates

1. **Root [`LICENSE`](../LICENSE):** Added full **Apache License, Version 2.0** text preceded by an explicit **Scope and Exclusions Notice** limiting coverage strictly to original SmartWaste AI source code, scripts, config, tests, and original documentation, and disclaiming third-party models (`introvoyz045/Trash-Net`, `google/siglip2-base-patch16-224`), upstream datasets (`garythung/trashnet`, UCI `RealWaste`), and excluded RealWaste-derived artifacts.
2. **[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md):** Documents:
   - `introvoyz045/Trash-Net` (and upstream mirror `prithivMLmods/Trash-Net`) and declared `Apache-2.0` terms + architectural modifications in SmartWaste AI.
   - `google/siglip2-base-patch16-224` declared `Apache-2.0` terms + Tschannen et al. (`arXiv:2502.14786`) citation.
   - `garythung/trashnet` upstream dataset (`MIT` License, Gary Thung & Mindy Yang, Stanford CS 229).
   - UCI `RealWaste` (`Dataset 908`, `https://archive.ics.uci.edu/dataset/908/realwaste`, Paper DOI `10.3390/info14120633`, UCI DOI `10.24432/C5SS4G`), explicitly documenting the conflicting **`CC BY-NC-SA 4.0`** (`realwaste-main/README.md`) vs. **`CC BY 4.0`** (UCI/MDPI metadata) terms and stating that RealWaste-derived artifacts are excluded pending clarification.
3. **[`README.md`](../README.md):** Updated cleanly to explain:
   - The trained five-class checkpoint (`best_five_class_head.pt`) is **not included**, and live five-class API/frontend predictions are **not immediately runnable** on a fresh clone (FastAPI starts cleanly in `503` `MODEL_UNAVAILABLE` mode without falling back to the 6-class head).
   - Step-by-step instructions to download RealWaste under its upstream terms and reproduce feature extraction + CPU head training, or supply a schema-compatible checkpoint.
   - Complete held-out test benchmarks (`86.80%` accuracy / `0.8674` Macro F1 vs `54.20%` / `0.5449` baseline), single-facility generalization caveats, and OOD/Textile limitations (`18.24%` Textile rejection / `81.76%` False Acceptance Rate).

---

## 4. Test Adaptation & Verification Results

To keep automated tests accurate both locally (with RealWaste & `best_five_class_head.pt`) and in public source-only clones (without excluded artifacts), unit tests in [`api/tests/test_api.py`](../api/tests/test_api.py), [`test_five_class_inference.py`](../test_five_class_inference.py), [`training/test_textile_dataset_schema.py`](../training/test_textile_dataset_schema.py), and [`evaluation/test_analyze_textile_ood.py`](../evaluation/test_analyze_textile_ood.py) were updated cleanly to use in-memory/synthetic heads when the real checkpoint is absent, verify `api.main.app`'s `503` degradation without fallback (`test_missing_checkpoint_returns_503_without_six_class_fallback`), and skip only real-checkpoint / real-dataset / CUDA checks cleanly via `skipif`.

| Check | Command / Environment | Result |
| --- | --- | --- |
| **Local Python Regression (`HF_HUB_OFFLINE=1`)** | `pytest test_model.py test_five_class_inference.py api/tests/ training/ evaluation/ -v` | **67 passed, 1 skipped, 0 failed** (`134.97s`; skipped only CUDA test) |
| **Source-Only Clean Copy (No Checkpoint, No Dataset)** | Copied `.gitignore`-filtered files to `%LOCALAPPDATA%\Temp\smartwaste_public_src_verify` and ran `pytest ... -v` | **65 passed, 3 skipped, 0 failed** (`40.79s`; skipped CUDA, `test_production_app_with_real_siglip_and_five_class_checkpoint`, and `test_real_workspace_calibration_manifest_strict_disjointness`) |
| **Frontend Tests & Production Build** | `cd frontend && npm test && npm run build` | **`vitest`: 5 passed (5)** (`src/App.test.tsx`); `tsc --noEmit && vite build`: **28 modules built**, exit `0` |
| **Local Research Artifact Preservation** | `Test-Path` & `certutil -hashfile` | `best_five_class_head.pt`, `locked_thresholds.json`, and all 3 gallery PNGs remain untouched on disk:<br>• `best_five_class_head.pt` SHA-256: `ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64`<br>• `locked_thresholds.json` SHA-256: `c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7` |

---

## 5. Remaining Legal Uncertainties

1. **RealWaste `CC BY-NC-SA 4.0` vs. `CC BY 4.0` Author Clarification:** Remains unresolved without written confirmation from the RealWaste authors (`Sam Single`, `Saeid Iranmanesh`, `Raad Raad`). If you ever decide to distribute `best_five_class_head.pt` or `RealWaste`-derived thumbnail galleries later, commercial distribution remains uncertain unless UCI's `CC BY 4.0` is formally confirmed to govern.
2. **RealWaste Filename/Prediction Metadata in CSVs:** Benchmark CSVs under `evaluation/results/` retain public benchmark accuracy tables, predictions, and relative filenames (`Cardboard_1.jpg`, SHA-256 hashes), but zero pixel data or weights.
3. **GitHub License Auto-Detection Behavior:** Prepending the **SCOPE AND EXCLUSIONS NOTICE** block inside root [`LICENSE`](../LICENSE) ensures human clarity that Apache-2.0 covers original code only, which may cause automated license-badge parsers (such as GitHub `licensee`) to classify the file as "Other / Custom" rather than standard `Apache-2.0` if strict exact-header matching is used.
