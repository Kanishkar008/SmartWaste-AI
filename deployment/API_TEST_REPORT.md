# SmartWaste AI — Phase 6, Step 1: Backend & API Test Report

> **Audit Outcome:** **NO HTTP Backend or REST API Exists in Repository**  
> All HTTP API checks are **NOT IMPLEMENTED / MISSING** (verified by full workspace inspection). Only the Phase 1 CLI pipeline (`main.py`) and Python inference utilities (`utils/prediction.py`, `utils/preprocessing.py`) exist today.

---

## 1. Repository Backend & Route Inspection

Inspected all top-level and module files (`main.py`, `model.py`, `config.py`, `utils/preprocessing.py`, `utils/prediction.py`, `requirements.txt`, `README.md`, `training/*`, `evaluation/*`):
- **Web Framework Dependencies:** None present in [requirements.txt](../requirements.txt) (lists only `torch>=2.1.0`, `transformers>=4.50.0`, `huggingface_hub>=0.25.0`, `pillow>=10.0.0`, `numpy>=1.24.0`, `pytest>=8.0.0`).
- **HTTP Server / Routes:** No FastAPI, Flask, Django, Gradio, or Streamlit application object or endpoint handler (`/health`, `/predict`, etc.) exists.
- **Actual Backend Execution Mechanism Today:** Direct synchronous CLI invocation via `python main.py --image <path>`, which calls `utils.prediction.predict_image()` using the **Phase 1 6-class Hugging Face head** (not the Phase 4 `best_five_class_head.pt` 5-class head).

---

## 2. API Verification Matrix (Section 3 Checklist)

| API Test Item | Current Status | Observed Evidence / Findings |
| --- | --- | --- |
| **HTTP Backend Startup** | **MISSING (Not Implemented)** | No web server entrypoint (`uvicorn`, `gunicorn`, `flask run`, etc.) exists in the workspace. |
| **Health Endpoint (`GET /health`)** | **MISSING (Not Implemented)** | No health endpoint exists. |
| **Image Upload Endpoint (`POST /predict`)** | **MISSING (Not Implemented)** | No multipart upload endpoint exists. |
| **Valid Image HTTP Response & JSON** | **MISSING (Not Implemented)** | No JSON API response exists. Equivalent underlying CLI (`main.py --image Cardboard_101.jpg --device cpu`) ran in `672.68 ms` returning **6 classes including `Trash`** (not the 5-class checkpoint). Equivalent direct 5-class Python pipeline (`best_five_class_head.pt`) verified across 5 validation images (`Cardboard_103.jpg`, `Glass_101.jpg`, `Metal_1.jpg`, `Paper_103.jpg`, `Plastic_105.jpg`) with valid probabilities summing to `1.000000`. |
| **Invalid File HTTP Response** | **MISSING (Not Implemented)** | No HTTP status handling (`400`/`422`). Underlying CLI (`main.py --image` on corrupt bytes via `preprocess_image`) raises `ImagePreprocessingError` / exit code `1`. |
| **Unsupported Image Format HTTP Response** | **MISSING (Not Implemented)** | No HTTP `415`/`400` handler. Underlying CLI (`python main.py --image README.md --device cpu`) exits `1` with `Error: Unsupported image extension '.md'. Supported extensions: .jpg, .jpeg, .png, .webp, .bmp, .tiff, .tif`. |
| **Missing Upload HTTP Response** | **MISSING (Not Implemented)** | No multipart validation (`422`/`400`). CLI `argparse` requires `--image`. |
| **Oversized Upload Limit (`413`)** | **MISSING (Not Implemented)** | No max file-size check exists anywhere in `utils/preprocessing.py` or `main.py` (only PIL image decode & extension check exist). |
| **Backend Exception Handling & Schema** | **PARTIAL (Python/CLI Only)** | Python exceptions (`FileNotFoundError`, `ImagePreprocessingError`, `ModelLoadError`, `ValueError`) are caught cleanly in `main.py` (`stderr` + exit code `1`), but there is no HTTP exception middleware or JSON error payload. |

---

## 3. Required Backend Additions Before Public GitHub Release

1. Implement a web backend module (e.g., `app.py` / `backend/api.py` using FastAPI + Uvicorn) loading:
   - Frozen `SiglipVisionTransformer` (`model.vision_model`) + `AutoImageProcessor` (with clean local-cache fallback when offline), and
   - `training/outputs/five_class_head/best_five_class_head.pt` for strict 5-class classification (`cardboard`, `glass`, `metal`, `paper`, `plastic`).
2. Expose documented endpoints:
   - `GET /health` returning service status, model loaded flag, checkpoint SHA-256 / 5-class metadata, and device (`cpu`/`cuda`).
   - `POST /predict` accepting `multipart/form-data` image upload (`UploadFile`).
3. Enforce HTTP upload hardening:
   - Max byte limit (e.g., `10 MB` -> HTTP `413 Payload Too Large`).
   - Empty / missing file guard (HTTP `400` / `422`).
   - Extension + magic-byte / PIL `ImageOps` validation -> HTTP `400` / `415` JSON error without stack traces or temporary-file leaks.
   - Explicit response JSON fields: `predicted_category`, `confidence`, `confidence_threshold`, `is_low_confidence`, `warning`, `class_probabilities` (5 keys summing to `1.0`), `inference_time_ms`, `device`, plus explicit closed-set disclaimer (`ood_warning` / unsupported material notice — **without** claiming open-world reliability).
4. Add automated `TestClient` API tests covering startup, `/health`, valid upload, corrupt bytes, `.txt`/`.md` unsupported format, missing file field, and oversized upload.
