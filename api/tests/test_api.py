"""FastAPI TestClient suite for SmartWaste AI five-class inference API (Phase 6, Step 3)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from api.config import FIVE_CLASSES, MAX_UPLOAD_BYTES, MODEL_IDENTIFIER
from api.main import app as production_app
from api.main import create_app
from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FiveClassWasteHead,
)
from utils.five_class_prediction import (
    DEFAULT_FIVE_CLASS_CHECKPOINT,
    CheckpointLoadError,
)
LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "ood_detection" / "locked_thresholds.json"
)
SANITIZED_LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "release_sanitized" / "locked_thresholds.json"
)
EXPECTED_CKPT_SHA256 = "ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64"
EXPECTED_LOCKED_SHA256 = "c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7"


class _DummyVisionModel(nn.Module):
    """Lightweight deterministic mock vision backbone returning (B, 196, 768) tokens."""

    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        tokens = torch.zeros((b, 196, EXPECTED_INPUT_DIM), dtype=torch.float32)
        mean_rgb = pixel_values.mean(dim=(2, 3))
        tokens[:, :, :3] = mean_rgb.unsqueeze(1)
        return SimpleNamespace(last_hidden_state=tokens)


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        arr = np.array(images, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return {"pixel_values": tensor}


def _image_bytes(fmt: str = "PNG", size: tuple[int, int] = (96, 96), color=(110, 160, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_counting_loader():
    calls = {"count": 0}
    head = FiveClassWasteHead(
        input_dim=EXPECTED_INPUT_DIM,
        hidden_dim=128,
        num_classes=len(FIVE_CLASS_ID2LABEL),
        dropout=0.25,
        seed=42,
    )
    head.eval()
    for param in head.parameters():
        param.requires_grad = False
    id2label = dict(FIVE_CLASS_ID2LABEL)
    vision_model = _DummyVisionModel()
    vision_model.eval()
    processor = _DummyProcessor()

    def _loader():
        calls["count"] += 1
        return vision_model, processor, head, id2label, torch.device("cpu")

    return _loader, calls


def _assert_no_internal_leaks(text: str) -> None:
    lowered = text.lower()
    assert "c:\\users" not in lowered
    assert "traceback" not in lowered
    assert ".pt" not in text or "best_five_class_head.pt" not in text


def test_health_endpoint_ok() -> None:
    loader, calls = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    with TestClient(test_app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] == "cpu"
    assert body["model_identifier"] == MODEL_IDENTIFIER
    assert tuple(body["supported_classes"]) == FIVE_CLASSES
    assert body["error"] is None
    assert calls["count"] == 1


def test_valid_prediction_five_probabilities_and_sum_to_one() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    png_bytes = _image_bytes("PNG")
    jpg_bytes = _image_bytes("JPEG")

    with TestClient(test_app) as client:
        for fname, data, mime in [
            ("waste.png", png_bytes, "image/png"),
            ("waste.jpg", jpg_bytes, "image/jpeg"),
        ]:
            resp = client.post("/predict", files={"file": (fname, data, mime)})
            assert resp.status_code == 200
            body = resp.json()
            assert body["predicted_category"] in FIVE_CLASSES
            assert 0.0 <= body["confidence"] <= 1.0
            probs = body["class_probabilities"]
            assert set(probs.keys()) == set(FIVE_CLASSES)
            assert len(probs) == 5
            assert "trash" not in probs
            assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
            assert body["inference_time_ms"] > 0.0
            assert body["model_identifier"] == MODEL_IDENTIFIER


def test_missing_upload_returns_structured_error() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    with TestClient(test_app) as client:
        # 1. Completely missing 'file' form field
        resp_missing = client.post("/predict")
        assert resp_missing.status_code == 400
        err_missing = resp_missing.json()
        assert err_missing["error_code"] == "MISSING_UPLOAD"
        _assert_no_internal_leaks(resp_missing.text)

        # 2. Empty file payload
        resp_empty = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert resp_empty.status_code == 400
        assert resp_empty.json()["error_code"] == "EMPTY_UPLOAD"


def test_corrupt_image_rejected() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    with TestClient(test_app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-payload-1234", "image/jpeg")},
        )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error_code"] == "CORRUPT_IMAGE"
    _assert_no_internal_leaks(resp.text)


def test_unsupported_format_and_spoofed_container_rejected() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    gif_bytes = _image_bytes("GIF")

    with TestClient(test_app) as client:
        # Disallowed file extension
        resp_txt = client.post(
            "/predict",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert resp_txt.status_code == 415
        assert resp_txt.json()["error_code"] == "UNSUPPORTED_FILE_EXTENSION"

        # GIF container disguised with .jpg extension and image/jpeg MIME type
        resp_spoof = client.post(
            "/predict",
            files={"file": ("disguised.jpg", gif_bytes, "image/jpeg")},
        )
        assert resp_spoof.status_code == 415
        assert resp_spoof.json()["error_code"] == "UNSUPPORTED_IMAGE_FORMAT"


def test_oversized_upload_rejected() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader, max_upload_bytes=MAX_UPLOAD_BYTES)
    oversized_payload = b"\xff\xd8\xff" + (b"\x00" * MAX_UPLOAD_BYTES)

    with TestClient(test_app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized_payload, "image/jpeg")},
        )
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "UPLOAD_TOO_LARGE"
    _assert_no_internal_leaks(resp.text)


def test_invalid_mime_type_rejected_and_client_mime_not_trusted_alone() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    valid_png = _image_bytes("PNG")

    with TestClient(test_app) as client:
        # 1. Valid PNG bytes with disallowed MIME header
        resp_bad_mime = client.post(
            "/predict",
            files={"file": ("valid.png", valid_png, "text/plain")},
        )
        assert resp_bad_mime.status_code == 415
        assert resp_bad_mime.json()["error_code"] == "UNSUPPORTED_MIME_TYPE"

        # 2. Client spoofs image/png MIME on arbitrary non-image bytes -> must still fail decode
        resp_spoof_mime = client.post(
            "/predict",
            files={"file": ("payload.png", b"<html><script>alert(1)</script></html>", "image/png")},
        )
        assert resp_spoof_mime.status_code == 400
        assert resp_spoof_mime.json()["error_code"] == "CORRUPT_IMAGE"


def test_model_initialization_failure_does_not_fallback_to_six_class() -> None:
    def _failing_loader():
        raise CheckpointLoadError(r"C:\secret\internal\path\missing_head.pt")

    broken_app = create_app(model_loader=_failing_loader)
    with TestClient(broken_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        health_body = health_resp.json()
        assert health_body["status"] == "unavailable"
        assert health_body["model_loaded"] is False
        assert "C:\\secret" not in health_resp.text

        pred_resp = client.post(
            "/predict",
            files={"file": ("waste.png", _image_bytes("PNG"), "image/png")},
        )
        assert pred_resp.status_code == 503
        assert pred_resp.json()["error_code"] == "MODEL_UNAVAILABLE"
        _assert_no_internal_leaks(pred_resp.text)


def test_model_loaded_only_once_across_repeated_requests(tmp_path: Path) -> None:
    loader, calls = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    png_bytes = _image_bytes("PNG", color=(30, 200, 120))

    with TestClient(test_app) as client:
        assert calls["count"] == 1
        assert client.get("/health").status_code == 200
        for _ in range(5):
            r = client.post("/predict", files={"file": ("sample.png", png_bytes, "image/png")})
            assert r.status_code == 200
        # Invalid request also must not reload model
        client.post("/predict", files={"file": ("bad.jpg", b"bad", "image/jpeg")})
        assert calls["count"] == 1

    # Confirm no uploaded sample files were saved inside the project
    assert not (PROJECT_ROOT / "sample.png").exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not DEFAULT_FIVE_CLASS_CHECKPOINT.exists(),
    reason="Trained five-class checkpoint (best_five_class_head.pt) is excluded from public source-only release.",
)
def test_production_app_with_real_siglip_and_five_class_checkpoint() -> None:
    """Exercise the real default `api.main.app` (SigLIP backbone + best_five_class_head.pt)."""
    img_bytes = _image_bytes("PNG", size=(224, 224), color=(180, 140, 100))
    with TestClient(production_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True
        assert tuple(h.json()["supported_classes"]) == FIVE_CLASSES

        r = client.post("/predict", files={"file": ("real_pipe.png", img_bytes, "image/png")})
        assert r.status_code == 200
        data = r.json()
        assert data["predicted_category"] in FIVE_CLASSES
        assert set(data["class_probabilities"].keys()) == set(FIVE_CLASSES)
        assert math.isclose(sum(data["class_probabilities"].values()), 1.0, abs_tol=1e-4)

    # Protected checkpoint and locked OOD thresholds remain untouched (when present locally)
    assert _sha256(DEFAULT_FIVE_CLASS_CHECKPOINT) == EXPECTED_CKPT_SHA256
    if SANITIZED_LOCKED_THRESHOLDS_PATH.exists():
        sanitized_payload = json.loads(SANITIZED_LOCKED_THRESHOLDS_PATH.read_text(encoding="utf-8"))
        assert sanitized_payload["checkpoint"]["sha256"] == EXPECTED_CKPT_SHA256
    if LOCKED_THRESHOLDS_PATH.exists():
        assert _sha256(LOCKED_THRESHOLDS_PATH) == EXPECTED_LOCKED_SHA256


def test_missing_checkpoint_returns_503_without_six_class_fallback(tmp_path: Path) -> None:
    """When best_five_class_head.pt is absent (e.g., fresh public clone), API degrades to 503 cleanly."""
    from api.main import _default_model_loader

    missing_ckpt = tmp_path / "missing_five_class_head.pt"
    test_app = create_app(model_loader=lambda: _default_model_loader(checkpoint_path=missing_ckpt))
    with TestClient(test_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        health_body = health_resp.json()
        assert health_body["status"] == "unavailable"
        assert health_body["model_loaded"] is False
        _assert_no_internal_leaks(health_resp.text)

        pred_resp = client.post(
            "/predict",
            files={"file": ("waste.png", _image_bytes("PNG"), "image/png")},
        )
        assert pred_resp.status_code == 503
        assert pred_resp.json()["error_code"] == "MODEL_UNAVAILABLE"
        _assert_no_internal_leaks(pred_resp.text)


def test_cors_allows_only_configured_dev_origins() -> None:
    loader, _ = _build_counting_loader()
    test_app = create_app(model_loader=loader)
    with TestClient(test_app) as client:
        allowed_resp = client.get(
            "/health",
            headers={"Origin": "http://127.0.0.1:5173"},
        )
        assert allowed_resp.status_code == 200
        assert allowed_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

        preflight = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

        blocked_resp = client.get(
            "/health",
            headers={"Origin": "https://untrusted.example.com"},
        )
        assert blocked_resp.status_code == 200
        assert blocked_resp.headers.get("access-control-allow-origin") is None
