"""FastAPI backend application for SmartWaste AI five-class waste classification."""

from __future__ import annotations

import io
import logging
import math
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from api.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    BACKBONE_MODEL_ID,
    CHECKPOINT_PATH,
    CLOSED_SET_DISCLAIMER,
    CONFIDENCE_THRESHOLD,
    CORS_ALLOWED_ORIGINS,
    DEFAULT_DEVICE,
    FIVE_CLASSES,
    MAX_UPLOAD_BYTES,
    MODEL_IDENTIFIER,
    READ_CHUNK_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIME_TYPES,
    SUPPORTED_PIL_FORMATS,
)
from api.schemas import ErrorResponse, HealthResponse, PredictionResponse
from utils.five_class_prediction import (
    load_five_class_pipeline,
    predict_five_class_image,
)
from utils.preprocessing import ImagePreprocessingError

logger = logging.getLogger(__name__)

ModelLoaderFn = Callable[[], tuple[Any, Any, Any, dict[int, str], Any]]


class APIRequestError(Exception):
    """Controlled HTTP error with sanitized JSON payload."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


def _default_model_loader(
    model_id: str = BACKBONE_MODEL_ID,
    checkpoint_path: Path = CHECKPOINT_PATH,
    device: str = DEFAULT_DEVICE,
) -> tuple[Any, Any, Any, dict[int, str], Any]:
    """Load the five-class pipeline strictly once; never falls back to 6-class."""
    return load_five_class_pipeline(
        model_id=model_id,
        checkpoint_path=checkpoint_path,
        device=device,
    )


async def _read_upload_bytes_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read upload stream incrementally and abort immediately if size exceeds `max_bytes`."""
    chunks: list[bytes] = []
    total_size = 0
    chunk_limit = min(READ_CHUNK_BYTES, max_bytes + 1)

    while True:
        chunk = await upload.read(chunk_limit)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise APIRequestError(
                status_code=413,
                error_code="UPLOAD_TOO_LARGE",
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    if total_size == 0:
        raise APIRequestError(
            status_code=400,
            error_code="EMPTY_UPLOAD",
            detail="Uploaded file is empty.",
        )

    return b"".join(chunks)


def _decode_and_validate_image_bytes(
    raw_bytes: bytes,
    filename: str | None,
    content_type: str | None,
) -> Image.Image:
    """Validate upload metadata and decode actual in-memory image bytes securely."""
    clean_name = (filename or "").strip()
    if not clean_name:
        raise APIRequestError(
            status_code=400,
            error_code="MISSING_FILENAME",
            detail="Uploaded file must include a valid image filename.",
        )

    ext = Path(clean_name).suffix.lower()
    if not ext or ext not in SUPPORTED_EXTENSIONS:
        raise APIRequestError(
            status_code=415,
            error_code="UNSUPPORTED_FILE_EXTENSION",
            detail=(
                "Unsupported image file extension. Allowed formats: "
                + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            ),
        )

    if content_type is not None and content_type.strip():
        normalized_mime = content_type.split(";", 1)[0].strip().lower()
        if normalized_mime not in SUPPORTED_MIME_TYPES:
            raise APIRequestError(
                status_code=415,
                error_code="UNSUPPORTED_MIME_TYPE",
                detail="Unsupported media type for image upload.",
            )

    # Never trust filename or MIME type alone: verify actual container and full pixel decode
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            actual_format = (probe_img.format or "").upper()
            if actual_format not in SUPPORTED_PIL_FORMATS:
                raise APIRequestError(
                    status_code=415,
                    error_code="UNSUPPORTED_IMAGE_FORMAT",
                    detail="File contents do not match a supported image format.",
                )
            probe_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb_image = ImageOps.exif_transpose(img).convert("RGB")
    except APIRequestError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise APIRequestError(
            status_code=400,
            error_code="CORRUPT_IMAGE",
            detail="Uploaded image file is corrupted or unreadable.",
        )

    if rgb_image.width <= 0 or rgb_image.height <= 0:
        raise APIRequestError(
            status_code=400,
            error_code="INVALID_IMAGE_DIMENSIONS",
            detail="Uploaded image has invalid dimensions.",
        )

    return rgb_image


def create_app(
    model_loader: ModelLoaderFn | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    cors_origins: tuple[str, ...] | list[str] | None = None,
) -> FastAPI:
    """Create a configured FastAPI instance that loads the 5-class pipeline once at startup."""
    loader = model_loader or _default_model_loader

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.model_bundle = None
        app_instance.state.model_loaded = False
        app_instance.state.device = None
        app_instance.state.init_error = None

        try:
            vision_model, processor, head, id2label, resolved_device = loader()
            if tuple(id2label.get(i) for i in range(len(FIVE_CLASSES))) != FIVE_CLASSES:
                raise RuntimeError("Loaded checkpoint classes do not match expected 5 classes.")
            app_instance.state.model_bundle = (vision_model, processor, head, id2label)
            app_instance.state.model_loaded = True
            app_instance.state.device = str(resolved_device)
        except Exception as exc:
            # Never silently fall back to 6-class model and never expose host paths
            logger.exception("Five-class model initialization failed during API startup: %s", exc)
            app_instance.state.model_bundle = None
            app_instance.state.model_loaded = False
            app_instance.state.device = None
            app_instance.state.init_error = (
                "Five-class inference model failed to initialize. Check server logs."
            )

        try:
            yield
        finally:
            app_instance.state.model_bundle = None
            app_instance.state.model_loaded = False

    application = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        lifespan=lifespan,
    )
    allowed_origins = list(CORS_ALLOWED_ORIGINS if cors_origins is None else cors_origins)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )
    application.state.max_upload_bytes = max_upload_bytes
    application.state.confidence_threshold = confidence_threshold

    @application.exception_handler(APIRequestError)
    async def _handle_api_request_error(_: Request, exc: APIRequestError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error_code=exc.error_code, detail=exc.detail).model_dump(),
        )

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        missing_file = any(
            err.get("type") == "missing" and "file" in err.get("loc", ())
            for err in exc.errors()
        )
        error_code = "MISSING_UPLOAD" if missing_file else "INVALID_REQUEST"
        detail = (
            "An image file must be provided in the 'file' form-data field."
            if missing_file
            else "Malformed request payload."
        )
        return JSONResponse(
            status_code=400 if missing_file else 422,
            content=ErrorResponse(error_code=error_code, detail=detail).model_dump(),
        )

    @application.exception_handler(Exception)
    async def _handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in API request: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error_code="INTERNAL_SERVER_ERROR",
                detail="An internal error occurred while processing the request.",
            ).model_dump(),
        )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> JSONResponse:
        loaded = bool(getattr(request.app.state, "model_loaded", False))
        device = getattr(request.app.state, "device", None)
        init_error = getattr(request.app.state, "init_error", None)

        payload = HealthResponse(
            status="ok" if loaded else "unavailable",
            model_loaded=loaded,
            device=device,
            model_identifier=MODEL_IDENTIFIER,
            supported_classes=list(FIVE_CLASSES),
            closed_set_disclaimer=CLOSED_SET_DISCLAIMER,
            error=None if loaded else (init_error or "Model is not loaded."),
        )
        return JSONResponse(
            status_code=200 if loaded else 503,
            content=payload.model_dump(),
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["Inference"],
    )
    async def predict(
        request: Request,
        file: UploadFile = File(...),
    ) -> PredictionResponse:
        if not bool(getattr(request.app.state, "model_loaded", False)):
            raise APIRequestError(
                status_code=503,
                error_code="MODEL_UNAVAILABLE",
                detail="Five-class classification model is unavailable.",
            )

        bundle = request.app.state.model_bundle
        if bundle is None:
            raise APIRequestError(
                status_code=503,
                error_code="MODEL_UNAVAILABLE",
                detail="Five-class classification model is unavailable.",
            )

        vision_model, processor, head, _ = bundle
        rgb_image = None
        try:
            raw_bytes = await _read_upload_bytes_bounded(file, request.app.state.max_upload_bytes)
            rgb_image = _decode_and_validate_image_bytes(
                raw_bytes=raw_bytes,
                filename=file.filename,
                content_type=file.content_type,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = predict_five_class_image(
                    image_input=rgb_image,
                    vision_model=vision_model,
                    processor=processor,
                    head=head,
                    device=request.app.state.device,
                    confidence_threshold=request.app.state.confidence_threshold,
                )
        except APIRequestError:
            raise
        except ImagePreprocessingError:
            raise APIRequestError(
                status_code=400,
                error_code="IMAGE_PREPROCESSING_ERROR",
                detail="Failed to preprocess uploaded image.",
            )
        except Exception as exc:
            logger.exception("Five-class inference failed: %s", exc)
            raise APIRequestError(
                status_code=500,
                error_code="INFERENCE_ERROR",
                detail="Model inference failed.",
            )
        finally:
            if rgb_image is not None:
                rgb_image.close()
            await file.close()

        probs = result["class_probabilities"]
        if set(probs.keys()) != set(FIVE_CLASSES) or not math.isclose(
            sum(probs.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3
        ):
            raise APIRequestError(
                status_code=500,
                error_code="INVALID_MODEL_OUTPUT",
                detail="Model output probabilities failed integrity validation.",
            )

        return PredictionResponse(
            predicted_category=result["predicted_category"],
            confidence=result["confidence"],
            class_probabilities=probs,
            inference_time_ms=result["inference_time_ms"],
            model_identifier=MODEL_IDENTIFIER,
            is_low_confidence=result["is_low_confidence"],
            warning=result["warning"],
            closed_set_disclaimer=CLOSED_SET_DISCLAIMER,
        )

    return application


app = create_app()
