# SmartWaste AI — Phase 6, Step 3: FastAPI Backend Implementation Report

> **Scope:** Standalone FastAPI HTTP backend built around the separate five-class inference pipeline (`utils/five_class_prediction.py`) without altering the legacy six-class pipeline (`main.py`, `model.py`, `config.py`, `utils/prediction.py`), trained checkpoint weights, locked OOD thresholds, or evaluation artifacts. No frontend UI or experimental OOD detector is implemented in this step.

---

## 1. Created Modules & Architecture

| File | Responsibility |
| --- | --- |
| [api/__init__.py](../api/__init__.py) | Exports `app` and `create_app`. |
| [api/config.py](../api/config.py) | Stores API metadata, `MODEL_IDENTIFIER`, `MAX_UPLOAD_BYTES = 10 MB`, `READ_CHUNK_BYTES = 1 MB`, allowed file extensions, MIME allowlist, PIL container allowlist (`JPEG`, `PNG`, `WEBP`, `BMP`, `TIFF`), five supported labels, and closed-set disclaimer. |
| [api/schemas.py](../api/schemas.py) | Defines `HealthResponse`, `PredictionResponse`, and sanitized `ErrorResponse`. |
| [api/main.py](../api/main.py) | Implements FastAPI `lifespan` one-time model startup loading, `GET /health`, `POST /predict`, chunked upload size enforcement, header + container + pixel validation, structured JSON exception handlers, and zero-fallback failure behavior. |
| [api/tests/test_api.py](../api/tests/test_api.py) | FastAPI `TestClient` suite verifying all 12 required endpoint, security, lifecycle, and invariance behaviors including real `api.main.app` end-to-end execution. |

---

## 2. Startup Command

Start the API server locally on CPU:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

*(In air-gapped / offline environments with pre-cached Hugging Face Hub snapshots, run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Interactive OpenAPI docs are served automatically at `http://127.0.0.1:8000/docs`.)*

---

## 3. Endpoints & Response Examples

### `GET /health`

- **Healthy (`200 OK`):**
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "device": "cpu",
    "model_identifier": "introvoyz045/Trash-Net (frozen SigLIP) + five_class_head (best_epoch=29)",
    "supported_classes": ["cardboard", "glass", "metal", "paper", "plastic"],
    "closed_set_disclaimer": "Closed-set prediction among cardboard, glass, metal, paper, and plastic only. Does not reliably detect unsupported waste (e.g., textiles, organics, vegetation); confidence is softmax probability, not guaranteed accuracy.",
    "error": null
  }
  ```
- **Startup Model Load Failure (`503 Service Unavailable`):** Returns `status: "unavailable"`, `model_loaded: false`, `error: "Five-class inference model failed to initialize. Check server logs."` (never falls back to 6-class inference or leaks host file paths).

### `POST /predict`

Accepts `multipart/form-data` with field `file`.

- **Valid Image — Illustrative Response Format (`200 OK`):**
  ```json
  {
    "predicted_category": "cardboard",
    "confidence": 0.9142,
    "class_probabilities": {
      "cardboard": 0.9142,
      "paper": 0.0518,
      "plastic": 0.0191,
      "metal": 0.0102,
      "glass": 0.0047
    },
    "inference_time_ms": 389.45,
    "model_identifier": "introvoyz045/Trash-Net (frozen SigLIP) + five_class_head (best_epoch=29)",
    "is_low_confidence": false,
    "warning": null,
    "closed_set_disclaimer": "Closed-set prediction among cardboard, glass, metal, paper, and plastic only. Does not reliably detect unsupported waste (e.g., textiles, organics, vegetation); confidence is softmax probability, not guaranteed accuracy."
  }
  ```
- **Example Upload (`curl`):**
  ```bash
  curl -X POST http://127.0.0.1:8000/predict -F "file=@path/to/waste.jpg"
  ```

---

## 4. Security & Upload Validation Results

Verified via automated `TestClient` tests in [api/tests/test_api.py](../api/tests/test_api.py):

| Security / Validation Control | Verification Result | Status & JSON Error Code |
| --- | --- | --- |
| **10 MB Max Upload Guard** | Streamed incremental read aborts immediately past `10 MB` (`MAX_UPLOAD_BYTES`) | `413` `UPLOAD_TOO_LARGE` |
| **Missing / Empty Upload** | Missing `file` field or `0`-byte upload rejected cleanly | `400` `MISSING_UPLOAD` / `EMPTY_UPLOAD` |
| **Extension + MIME Header Check** | Rejects `.txt` and disallowed MIME headers (e.g. `text/plain` on PNG bytes) | `415` `UNSUPPORTED_FILE_EXTENSION` / `UNSUPPORTED_MIME_TYPE` |
| **Spoofed Container / MIME Defense** | Rejects `.gif` bytes renamed `.jpg` with `image/jpeg` and HTML bytes spoofed as `image/png` (`Image.open().format`, `.verify()`, full `.load()`, EXIF + RGB decode in RAM) | `415` `UNSUPPORTED_IMAGE_FORMAT` / `400` `CORRUPT_IMAGE` |
| **Zero Disk Persistence** | Uploaded bytes processed exclusively via `io.BytesIO`; zero uploaded files written to disk | Verified |
| **No Internal Path / Trace Leaks** | Sanitized `ErrorResponse` handlers strip tracebacks and filesystem paths (`C:\...`) on `400`/`413`/`415`/`500`/`503` | Verified |
| **Single-Load Lifecycle & No Fallback** | `model_loader` invoked once during `lifespan` startup across repeated valid/invalid requests; initialization error disables `/predict` (`503`) rather than falling back to 6-class | Verified |

---

## 5. Exact Test & Regression Counts

All tests executed on CPU-only hardware (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):

1. **API Test Suite (`pytest api/tests/ -v`):**
   - **Passed:** `10`
   - **Failed:** `0`
   - **Skipped:** `0`
   - **Duration:** `65.41s` (`0:01:05`)

2. **Full Repository Regression Suite (`pytest test_model.py test_five_class_inference.py training/ evaluation/ api/tests/ -v`):**
   - **Passed:** `65`
   - **Failed:** `0`
   - **Skipped:** `1` (`test_model.py::test_cuda_inference_works_when_available` — expected skip without CUDA GPU)
   - **Duration:** `137.57s` (`0:02:17`)

3. **Artifact Invariance:** Verified inside tests that [best_five_class_head.pt](../training/outputs/five_class_head/best_five_class_head.pt) (`ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64`) and [locked_thresholds.json](../evaluation/results/ood_detection/locked_thresholds.json) (`c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7`) remain unmodified.
