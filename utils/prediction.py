"""Prediction pipeline and reliability checks for SmartWaste AI."""

import math
import time
import warnings
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from config import CONFIDENCE_THRESHOLD, MODEL_ID
from model import load_model, validate_model_config
from utils.preprocessing import preprocess_image


def _format_category_name(label: str) -> str:
    """Format a validated lowercase model label for display (e.g. 'plastic' -> 'Plastic')."""
    return label.strip().capitalize()


def predict_image(
    image_input: str | Path | Image.Image,
    model: Any = None,
    processor: Any = None,
    device: str | torch.device | None = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run waste classification on a single image path or PIL Image.

    Returns a dictionary containing:
        - predicted_category: Display label of the top predicted class.
        - predicted_class_id: Integer class ID from `model.config.id2label`.
        - confidence: Top-class softmax probability in [0, 1] (NOT accuracy).
        - confidence_threshold: Threshold used for the low-confidence check.
        - is_low_confidence: True if confidence < confidence_threshold.
        - warning: Warning string when confidence is low, else None.
        - class_probabilities: `{category: prob}` sorted in descending order.
        - inference_time_ms: Forward-pass inference latency in milliseconds.
        - device: Device string used for inference (`cpu` or `cuda`).
    """
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}."
        )

    if model is None or processor is None:
        model, processor, resolved_device = load_model(model_id=model_id, device=device)
    else:
        resolved_device = (
            torch.device(device) if device is not None else next(model.parameters()).device
        )
        model.eval()

    id2label = validate_model_config(model)
    inputs = preprocess_image(image_input, processor)
    model_inputs = {
        key: value.to(resolved_device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**model_inputs)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise ValueError("Model output does not contain 'logits'.")

        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError(f"Expected logits shape (1, num_classes), got {tuple(logits.shape)}.")

        if logits.shape[-1] != len(id2label):
            raise ValueError(
                f"Model output dimension ({logits.shape[-1]}) does not match "
                f"number of class labels ({len(id2label)})."
            )

        probabilities = torch.softmax(logits, dim=-1).squeeze(0)

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    prob_list = probabilities.detach().cpu().tolist()
    prob_sum = sum(prob_list)
    if not math.isclose(prob_sum, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError(f"Softmax probabilities must sum to ~1.0, got {prob_sum:.6f}.")

    # Build (class_id, formatted_name, prob) pairs and sort descending by probability
    ranked = sorted(
        (
            (class_id, _format_category_name(id2label[class_id]), float(prob))
            for class_id, prob in enumerate(prob_list)
        ),
        key=lambda item: item[2],
        reverse=True,
    )

    predicted_class_id, predicted_category, confidence = ranked[0]
    class_probabilities = {name: prob for _, name, prob in ranked}

    is_low_confidence = confidence < confidence_threshold
    warning_message = None
    if is_low_confidence:
        warning_message = (
            f"Low confidence prediction ({confidence:.2%} < {confidence_threshold:.2%} threshold). "
            "Confidence reflects model probability, not guaranteed accuracy; inspect the image manually."
        )
        warnings.warn(warning_message, UserWarning, stacklevel=2)

    return {
        "predicted_category": predicted_category,
        "predicted_class_id": predicted_class_id,
        "confidence": confidence,
        "confidence_threshold": confidence_threshold,
        "is_low_confidence": is_low_confidence,
        "warning": warning_message,
        "class_probabilities": class_probabilities,
        "inference_time_ms": inference_time_ms,
        "device": str(resolved_device),
    }
