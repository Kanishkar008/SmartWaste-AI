"""Configuration constants for the SmartWaste AI FastAPI backend."""

from __future__ import annotations

import os

from config import CONFIDENCE_THRESHOLD as BASE_CONFIDENCE_THRESHOLD
from config import MODEL_ID, SUPPORTED_IMAGE_EXTENSIONS
from utils.five_class_prediction import (
    DEFAULT_FIVE_CLASS_CHECKPOINT,
    EXPECTED_FIVE_CATEGORIES,
)

API_TITLE = "SmartWaste AI — Five-Class Recycling Classifier API"
API_DESCRIPTION = (
    "Closed-set five-class waste classification service using a frozen SigLIP vision "
    "backbone and the trained Phase 4 five-class classification head. Experimental OOD "
    "and textile detectors are not integrated; predictions are restricted to five supported "
    "material categories."
)
API_VERSION = "1.0.0"

# Safe public model identifier (never exposes host filesystem paths)
MODEL_IDENTIFIER = "introvoyz045/Trash-Net (frozen SigLIP) + five_class_head (best_epoch=29)"
BACKBONE_MODEL_ID = MODEL_ID
CHECKPOINT_PATH = DEFAULT_FIVE_CLASS_CHECKPOINT

# Runtime device & HTTP CORS configuration (defaults strictly to CPU & Vite dev origin)
DEFAULT_DEVICE = os.environ.get("SMARTWASTE_DEVICE", "cpu")
DEFAULT_HOST = os.environ.get("SMARTWASTE_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("SMARTWASTE_PORT", "8000"))

_DEFAULT_DEV_CORS = "http://127.0.0.1:5173,http://localhost:5173"
CORS_ALLOWED_ORIGINS = tuple(
    origin.strip()
    for origin in os.environ.get("SMARTWASTE_CORS_ORIGINS", _DEFAULT_DEV_CORS).split(",")
    if origin.strip() and origin.strip() != "*"
)

# Upload validation constraints
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB strict limit
READ_CHUNK_BYTES = 1024 * 1024  # 1 MB incremental read chunks

SUPPORTED_EXTENSIONS = frozenset(ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS)
SUPPORTED_MIME_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/pjpeg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "image/tiff",
    }
)
SUPPORTED_PIL_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})

FIVE_CLASSES = tuple(EXPECTED_FIVE_CATEGORIES)
CONFIDENCE_THRESHOLD = float(BASE_CONFIDENCE_THRESHOLD)

CLOSED_SET_DISCLAIMER = (
    "Closed-set prediction among cardboard, glass, metal, paper, and plastic only. "
    "Does not reliably detect unsupported waste (e.g., textiles, organics, vegetation); "
    "confidence is softmax probability, not guaranteed accuracy."
)
