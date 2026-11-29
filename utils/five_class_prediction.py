"""Separate five-class waste classification inference module (Phase 6, Step 2).

Uses the frozen SigLIP vision backbone (`introvoyz045/Trash-Net` via `model.load_model`)
paired with the trained Phase 4 five-class head checkpoint
(`training/outputs/five_class_head/best_five_class_head.pt`) while leaving the original
Phase 1 six-class inference path (`main.py`, `model.py`, `config.py`, `utils/prediction.py`)
completely unchanged.

Supported closed-set classes (0..4):
    cardboard, glass, metal, paper, plastic

Important scope note:
    This module is a closed-set classifier only. It does NOT perform reliable open-world
    out-of-distribution rejection and does NOT integrate any experimental OOD or textile
    detector.
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from config import CONFIDENCE_THRESHOLD, MODEL_ID
from model import ModelLoadError, get_device, load_model
from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FIVE_CLASS_LABEL2ID,
    FiveClassWasteHead,
)
from training.extract_features import prepare_frozen_vision_backbone
from utils.preprocessing import preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIVE_CLASS_CHECKPOINT = (
    PROJECT_ROOT / "training" / "outputs" / "five_class_head" / "best_five_class_head.pt"
)
EXPECTED_POOLING = "mean_last_hidden_state"
EXPECTED_FIVE_CATEGORIES = tuple(FIVE_CLASS_ID2LABEL[idx] for idx in range(len(FIVE_CLASS_ID2LABEL)))

# Cache loaded (vision_model, processor, head, id2label, device) cleanly by (model_id, ckpt, device)
_FIVE_CLASS_CACHE: dict[tuple[str, str, str], tuple[Any, Any, FiveClassWasteHead, dict[int, str], torch.device]] = {}


class CheckpointLoadError(RuntimeError):
    """Raised when the trained five-class head checkpoint is invalid or incompatible."""


def _normalize_label_mapping(raw_id2label: Any) -> dict[int, str]:
    """Normalize and strictly validate checkpoint `id2label` against the 5 classes."""
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise CheckpointLoadError("Checkpoint metadata is missing a valid `id2label` mapping.")

    try:
        normalized = {int(idx): str(label).strip().lower() for idx, label in raw_id2label.items()}
    except (TypeError, ValueError) as exc:
        raise CheckpointLoadError(f"Invalid `id2label` keys in checkpoint: {raw_id2label}") from exc

    if normalized != FIVE_CLASS_ID2LABEL:
        raise CheckpointLoadError(
            f"Checkpoint `id2label` {normalized} does not match expected five-class mapping "
            f"{FIVE_CLASS_ID2LABEL}."
        )
    return normalized


def load_five_class_head(
    checkpoint_path: str | Path = DEFAULT_FIVE_CLASS_CHECKPOINT,
    device: str | torch.device | None = "cpu",
    expected_backbone_model_id: str | None = MODEL_ID,
) -> tuple[FiveClassWasteHead, dict[int, str], dict[str, Any]]:
    """Strictly load and validate the Phase 4 five-class classifier head checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Five-class classifier checkpoint not found: {ckpt_path}")
    if not ckpt_path.is_file():
        raise CheckpointLoadError(f"Checkpoint path is not a file: {ckpt_path}")

    resolved_device = get_device(device)

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointLoadError(f"Failed to read checkpoint '{ckpt_path}': {exc}") from exc

    if not isinstance(ckpt, dict):
        raise CheckpointLoadError(
            f"Expected checkpoint payload dictionary, got {type(ckpt).__name__}."
        )

    required_keys = {"head_config", "head_state_dict", "id2label", "label2id"}
    missing_keys = sorted(required_keys - set(ckpt.keys()))
    if missing_keys:
        raise CheckpointLoadError(f"Checkpoint missing required metadata keys: {missing_keys}.")

    pooling = ckpt.get("pooling")
    if pooling is not None and pooling != EXPECTED_POOLING:
        raise CheckpointLoadError(
            f"Incompatible checkpoint pooling '{pooling}'; expected '{EXPECTED_POOLING}'."
        )

    backbone_id = ckpt.get("backbone_model_id")
    if (
        expected_backbone_model_id is not None
        and backbone_id is not None
        and backbone_id != expected_backbone_model_id
    ):
        raise CheckpointLoadError(
            f"Incompatible checkpoint backbone_model_id '{backbone_id}'; "
            f"expected '{expected_backbone_model_id}'."
        )

    id2label = _normalize_label_mapping(ckpt["id2label"])
    raw_label2id = ckpt["label2id"]
    if not isinstance(raw_label2id, dict):
        raise CheckpointLoadError("Checkpoint `label2id` must be a dictionary.")
    norm_label2id = {str(k).strip().lower(): int(v) for k, v in raw_label2id.items()}
    if norm_label2id != FIVE_CLASS_LABEL2ID:
        raise CheckpointLoadError(
            f"Checkpoint `label2id` {norm_label2id} does not match expected {FIVE_CLASS_LABEL2ID}."
        )

    cfg = ckpt["head_config"]
    if not isinstance(cfg, dict):
        raise CheckpointLoadError("Checkpoint `head_config` must be a dictionary.")

    try:
        input_dim = int(cfg["input_dim"])
        hidden_dim = int(cfg["hidden_dim"])
        num_classes = int(cfg["num_classes"])
        dropout = float(cfg["dropout"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointLoadError(f"Malformed `head_config` in checkpoint: {cfg}") from exc

    if input_dim != EXPECTED_INPUT_DIM:
        raise CheckpointLoadError(
            f"Incompatible checkpoint input_dim={input_dim}; expected {EXPECTED_INPUT_DIM}."
        )
    if num_classes != len(FIVE_CLASS_ID2LABEL):
        raise CheckpointLoadError(
            f"Incompatible checkpoint num_classes={num_classes}; expected {len(FIVE_CLASS_ID2LABEL)}."
        )

    try:
        head = FiveClassWasteHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            seed=None,
        )
        head.load_state_dict(ckpt["head_state_dict"], strict=True)
    except Exception as exc:
        raise CheckpointLoadError(
            f"Checkpoint architecture or weights incompatible with FiveClassWasteHead: {exc}"
        ) from exc

    for param in head.parameters():
        param.requires_grad = False
    head.to(resolved_device)
    head.eval()

    with torch.inference_mode():
        probe = head(torch.zeros((1, EXPECTED_INPUT_DIM), dtype=torch.float32, device=resolved_device))
    if probe.shape != (1, len(FIVE_CLASS_ID2LABEL)) or not torch.isfinite(probe).all():
        raise CheckpointLoadError(
            f"Sanity forward pass failed; expected finite shape (1, 5), got {tuple(probe.shape)}."
        )

    return head, id2label, ckpt


def extract_768d_features(
    vision_model: Any,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Extract `(B, 768)` mean-pooled `last_hidden_state` features under `torch.inference_mode()`."""
    with torch.inference_mode():
        outputs = vision_model(pixel_values=pixel_values)
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if last_hidden_state is None or last_hidden_state.ndim != 3:
            raise ValueError("`vision_model` output is missing 3D `last_hidden_state`.")
        features = torch.mean(last_hidden_state, dim=1)

    if features.ndim != 2 or features.shape[1] != EXPECTED_INPUT_DIM:
        raise ValueError(
            f"Expected pooled feature shape (B, {EXPECTED_INPUT_DIM}), got {tuple(features.shape)}."
        )
    if not torch.isfinite(features).all():
        raise ValueError("Extracted backbone features contain NaN or infinite values.")
    return features.to(torch.float32)


def load_five_class_pipeline(
    model_id: str = MODEL_ID,
    checkpoint_path: str | Path = DEFAULT_FIVE_CLASS_CHECKPOINT,
    device: str | torch.device | None = "cpu",
    force_reload: bool = False,
) -> tuple[Any, Any, FiveClassWasteHead, dict[int, str], torch.device]:
    """Load and cache the frozen SigLIP vision backbone, image processor, and trained 5-class head."""
    resolved_device = get_device(device)
    ckpt_resolved = str(Path(checkpoint_path).resolve())
    cache_key = (model_id, ckpt_resolved, str(resolved_device))

    if not force_reload and cache_key in _FIVE_CLASS_CACHE:
        return _FIVE_CLASS_CACHE[cache_key]

    head, id2label, _ = load_five_class_head(
        checkpoint_path=checkpoint_path,
        device=resolved_device,
        expected_backbone_model_id=model_id,
    )

    model, processor, resolved_device = load_model(
        model_id=model_id,
        device=resolved_device,
        force_reload=force_reload,
    )
    vision_model = prepare_frozen_vision_backbone(model)

    bundle = (vision_model, processor, head, id2label, resolved_device)
    _FIVE_CLASS_CACHE[cache_key] = bundle
    return bundle


def clear_five_class_cache() -> None:
    """Clear the cached five-class inference pipeline."""
    _FIVE_CLASS_CACHE.clear()


def predict_five_class_image(
    image_input: str | Path | Image.Image,
    vision_model: Any = None,
    processor: Any = None,
    head: FiveClassWasteHead | None = None,
    device: str | torch.device | None = "cpu",
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    model_id: str = MODEL_ID,
    checkpoint_path: str | Path = DEFAULT_FIVE_CLASS_CHECKPOINT,
) -> dict[str, Any]:
    """Classify a single waste image into the 5 supported materials without touching the 6-class path."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}."
        )

    if vision_model is None or processor is None or head is None:
        vision_model, processor, head, id2label, resolved_device = load_five_class_pipeline(
            model_id=model_id,
            checkpoint_path=checkpoint_path,
            device=device,
        )
    else:
        resolved_device = (
            torch.device(device)
            if device is not None
            else next(head.parameters()).device
        )
        vision_model.eval()
        head.eval()
        id2label = _normalize_label_mapping(getattr(head, "id2label", FIVE_CLASS_ID2LABEL))

    inputs = preprocess_image(image_input, processor)
    pixel_values = inputs["pixel_values"]
    if not isinstance(pixel_values, torch.Tensor):
        raise ValueError("Preprocessed 'pixel_values' must be a torch.Tensor.")
    pixel_values = pixel_values.to(resolved_device)

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    t_start = time.perf_counter()

    with torch.inference_mode():
        features = extract_768d_features(vision_model, pixel_values)
        features = features.to(next(head.parameters()).device)
        logits = head(features)
        if logits.ndim != 2 or logits.shape != (1, len(id2label)):
            raise ValueError(
                f"Expected logits shape (1, {len(id2label)}), got {tuple(logits.shape)}."
            )
        if not torch.isfinite(logits).all():
            raise ValueError("Classifier head returned NaN or infinite logits.")
        probabilities = torch.softmax(logits, dim=-1).squeeze(0)

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    inference_time_ms = (time.perf_counter() - t_start) * 1000.0

    prob_list = [float(p) for p in probabilities.detach().cpu().tolist()]
    prob_sum = sum(prob_list)
    if not math.isclose(prob_sum, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError(f"Softmax probabilities must sum to ~1.0, got {prob_sum:.6f}.")

    ranked = sorted(
        (
            (cls_id, id2label[cls_id], prob)
            for cls_id, prob in enumerate(prob_list)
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
            "Closed-set confidence reflects softmax distribution over 5 classes only, "
            "not guaranteed accuracy or unknown-material detection."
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
        "logits_shape": tuple(logits.shape),
        "probability_sum": prob_sum,
        "inference_time_ms": inference_time_ms,
        "device": str(resolved_device),
        "checkpoint_path": str(Path(checkpoint_path)),
    }
