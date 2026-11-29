"""Pydantic response schemas for the SmartWaste AI FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for `GET /health`."""

    status: str = Field(..., description="Overall API health status ('ok' or 'unavailable').")
    model_loaded: bool = Field(..., description="True when five-class model and head are ready.")
    device: str | None = Field(default=None, description="Active inference device ('cpu' or 'cuda').")
    model_identifier: str = Field(..., description="Safe public identifier of loaded model.")
    supported_classes: list[str] = Field(..., description="Five supported closed-set classes.")
    closed_set_disclaimer: str = Field(..., description="Visible scope and limitation statement.")
    error: str | None = Field(
        default=None,
        description="Sanitized initialization error status when `model_loaded` is false.",
    )


class PredictionResponse(BaseModel):
    """Response schema for `POST /predict`."""

    predicted_category: str = Field(..., description="Top predicted five-class material label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top softmax probability.")
    class_probabilities: dict[str, float] = Field(
        ..., description="Probabilities for all five supported classes, sorted descending."
    )
    inference_time_ms: float = Field(..., gt=0.0, description="Model inference latency in ms.")
    model_identifier: str = Field(..., description="Safe public identifier of loaded model.")
    is_low_confidence: bool = Field(..., description="True if confidence is below threshold.")
    warning: str | None = Field(default=None, description="Optional low-confidence warning.")
    closed_set_disclaimer: str = Field(..., description="Visible closed-set scope disclaimer.")


class ErrorResponse(BaseModel):
    """Uniform sanitized JSON error schema returned on API failures."""

    error_code: str = Field(..., description="Machine-readable error identifier.")
    detail: str = Field(..., description="Safe user-facing explanation without internal paths.")
