"""Model loading and validation for SmartWaste AI.

Verified Hugging Face repository inspection (`introvoyz045/Trash-Net`):
- `config.json` specifies `model_type: "siglip"`,
  `architectures: ["SiglipForImageClassification"]`, and `id2label` for the 6
  waste categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).
- `preprocessor_config.json` specifies `image_processor_type: "SiglipImageProcessor"`
  and `processor_class: "SiglipProcessor"`, but the repository does NOT include
  tokenizer files. Calling `AutoProcessor.from_pretrained(...)` therefore raises
  a `ValueError` when attempting to build an `AutoTokenizer`.
- Consequently, this module uses `AutoImageProcessor` (the verified image
  processor interface) alongside `AutoModelForImageClassification` (which
  resolves to `SiglipForImageClassification`).
"""

from typing import Any

import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from config import (
    EXPECTED_ARCHITECTURES,
    EXPECTED_CATEGORIES,
    EXPECTED_MODEL_TYPE,
    MODEL_ID,
)

# Module-level cache so the model and processor are loaded once per (model_id, device)
_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any, torch.device]] = {}


class ModelLoadError(RuntimeError):
    """Raised when the Hugging Face model or processor cannot be loaded or validated."""


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve the compute device, defaulting to CUDA when available, else CPU."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError("CUDA device requested, but CUDA is not available on this system.")
    return resolved


def validate_model_config(model: Any) -> dict[int, str]:
    """Validate that the loaded model config matches the expected 6 waste classes.

    Returns a normalized `{class_id: label}` mapping using `model.config.id2label`.
    Raises `ModelLoadError` if labels are missing, malformed, or contain unknown classes.
    """
    config = getattr(model, "config", None)
    if config is None:
        raise ModelLoadError("Loaded model does not expose a `config` attribute.")

    raw_id2label = getattr(config, "id2label", None)
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise ModelLoadError("Model config is missing a valid `id2label` mapping.")

    try:
        id2label = {int(idx): str(label).strip() for idx, label in raw_id2label.items()}
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(f"Invalid `id2label` keys in model config: {raw_id2label}") from exc

    expected_indices = list(range(len(id2label)))
    if sorted(id2label.keys()) != expected_indices:
        raise ModelLoadError(
            f"Expected contiguous class IDs {expected_indices}, got {sorted(id2label.keys())}."
        )

    num_labels = getattr(config, "num_labels", None)
    if num_labels is not None and int(num_labels) != len(id2label):
        raise ModelLoadError(
            f"Model `num_labels` ({num_labels}) does not match `id2label` count ({len(id2label)})."
        )

    # Reject unknown or missing categories rather than silently remapping them
    normalized_labels = {label.lower() for label in id2label.values()}
    expected_set = set(EXPECTED_CATEGORIES)
    unknown_labels = normalized_labels - expected_set
    missing_labels = expected_set - normalized_labels
    if unknown_labels or missing_labels:
        raise ModelLoadError(
            "Model labels do not match the expected 6 waste categories. "
            f"Unknown: {sorted(unknown_labels)}, Missing: {sorted(missing_labels)}."
        )

    # Verify classification head output dimension when exposed on the model
    classifier = getattr(model, "classifier", None)
    out_features = getattr(classifier, "out_features", None)
    if out_features is not None and int(out_features) != len(id2label):
        raise ModelLoadError(
            f"Classifier output dimension ({out_features}) does not match "
            f"number of labels ({len(id2label)})."
        )

    return id2label


def load_model(
    model_id: str = MODEL_ID,
    device: str | torch.device | None = None,
    force_reload: bool = False,
) -> tuple[Any, Any, torch.device]:
    """Load and cache the pretrained model and official image processor.

    Args:
        model_id: Hugging Face model repository identifier.
        device: Target device (`"cpu"`, `"cuda"`, `torch.device`, or `None` for auto).
        force_reload: Bypass the in-memory cache and reload from local cache/Hub.

    Returns:
        Tuple of `(model, processor, resolved_device)` with model in `.eval()` mode.
    """
    resolved_device = get_device(device)
    cache_key = (model_id, str(resolved_device))

    if not force_reload and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        hf_config = AutoConfig.from_pretrained(model_id)

        model_type = getattr(hf_config, "model_type", None)
        architectures = tuple(getattr(hf_config, "architectures", None) or ())
        if model_type != EXPECTED_MODEL_TYPE:
            raise ModelLoadError(
                f"Unexpected model_type '{model_type}'; expected '{EXPECTED_MODEL_TYPE}'."
            )
        if architectures and not any(arch in EXPECTED_ARCHITECTURES for arch in architectures):
            raise ModelLoadError(
                f"Unexpected model architectures {architectures}; "
                f"expected one of {EXPECTED_ARCHITECTURES}."
            )

        # Use AutoImageProcessor because the repo only provides image preprocessing config
        # (no tokenizer files for SiglipProcessor).
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load pretrained model or processor for '{model_id}': {exc}"
        ) from exc

    validate_model_config(model)
    model.to(resolved_device)
    model.eval()

    _MODEL_CACHE[cache_key] = (model, processor, resolved_device)
    return model, processor, resolved_device


def clear_model_cache() -> None:
    """Clear the in-memory model cache (primarily useful for tests)."""
    _MODEL_CACHE.clear()
