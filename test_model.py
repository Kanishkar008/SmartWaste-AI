"""Automated tests for SmartWaste AI (Phase 1)."""

import math
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from config import EXPECTED_CATEGORIES, MODEL_ID
from model import ModelLoadError, load_model, validate_model_config
from utils.prediction import predict_image
from utils.preprocessing import ImagePreprocessingError, preprocess_image

EXPECTED_DISPLAY_CATEGORIES = {cat.capitalize() for cat in EXPECTED_CATEGORIES}


def _create_sample_rgb_image(color: tuple[int, int, int] = (40, 140, 220)) -> Image.Image:
    """Create a deterministic synthetic RGB image for testing."""
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :] = color
    # Add a simple contrasting rectangle so the image is non-uniform
    arr[64:192, 64:192] = (230, 230, 230)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture(scope="module")
def loaded_bundle():
    """Load the Hugging Face model and processor once for the test module."""
    return load_model(MODEL_ID)


def test_model_loads_successfully(loaded_bundle):
    """1. Verify model and processor load cleanly, in eval mode, with caching."""
    model, processor, device = loaded_bundle

    assert model is not None
    assert processor is not None
    assert device.type in {"cpu", "cuda"}
    assert not model.training, "Model must be set to evaluation mode."

    # Subsequent calls should reuse the in-memory cache rather than reloading
    cached_model, cached_processor, cached_device = load_model(MODEL_ID, device=device)
    assert cached_model is model
    assert cached_processor is processor
    assert cached_device == device


def test_image_preprocessing_works(loaded_bundle, tmp_path):
    """2. Verify preprocessing handles PIL images, non-RGB modes, and file paths."""
    _, processor, _ = loaded_bundle

    # PIL RGB image
    rgb_img = _create_sample_rgb_image()
    pil_inputs = preprocess_image(rgb_img, processor)
    assert "pixel_values" in pil_inputs
    assert isinstance(pil_inputs["pixel_values"], torch.Tensor)
    assert pil_inputs["pixel_values"].shape == (1, 3, 224, 224)
    assert pil_inputs["pixel_values"].dtype == torch.float32

    # Non-RGB PIL image (RGBA) should convert cleanly to RGB
    rgba_img = rgb_img.convert("RGBA")
    rgba_inputs = preprocess_image(rgba_img, processor)
    assert rgba_inputs["pixel_values"].shape == (1, 3, 224, 224)

    # File path input
    img_path = tmp_path / "sample_waste.png"
    rgb_img.save(img_path, format="PNG")
    path_inputs = preprocess_image(img_path, processor)
    assert path_inputs["pixel_values"].shape == (1, 3, 224, 224)
    assert torch.allclose(pil_inputs["pixel_values"], path_inputs["pixel_values"])


def test_prediction_returns_valid_class(loaded_bundle):
    """3. Verify prediction output fields and valid predicted category."""
    model, processor, device = loaded_bundle
    img = _create_sample_rgb_image()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = predict_image(img, model=model, processor=processor, device=device)

    assert result["predicted_category"] in EXPECTED_DISPLAY_CATEGORIES
    assert isinstance(result["predicted_class_id"], int)
    assert 0 <= result["predicted_class_id"] < len(EXPECTED_CATEGORIES)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["inference_time_ms"] > 0.0


def test_all_class_probabilities_are_valid(loaded_bundle):
    """4. Verify all 6 class probabilities are valid, present, and sorted descending."""
    model, processor, device = loaded_bundle
    img = _create_sample_rgb_image()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = predict_image(img, model=model, processor=processor, device=device)

    probs = result["class_probabilities"]
    assert set(probs.keys()) == EXPECTED_DISPLAY_CATEGORIES
    assert len(probs) == 6

    prob_values = list(probs.values())
    assert all(0.0 <= p <= 1.0 for p in prob_values)
    assert prob_values == sorted(prob_values, reverse=True)

    top_label, top_prob = next(iter(probs.items()))
    assert top_label == result["predicted_category"]
    assert math.isclose(top_prob, result["confidence"], rel_tol=1e-7, abs_tol=1e-7)


def test_probability_distribution_sums_to_one(loaded_bundle):
    """5. Verify softmax class probabilities sum approximately to 1.0."""
    model, processor, device = loaded_bundle
    img = _create_sample_rgb_image()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = predict_image(img, model=model, processor=processor, device=device)

    total_prob = sum(result["class_probabilities"].values())
    assert math.isclose(total_prob, 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_invalid_image_files_handled_properly(loaded_bundle, tmp_path):
    """6. Verify missing, corrupted, unsupported, and non-image inputs raise errors."""
    _, processor, _ = loaded_bundle

    # Missing file
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "does_not_exist.jpg", processor)

    # Directory instead of file
    with pytest.raises(ImagePreprocessingError):
        preprocess_image(tmp_path, processor)

    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImagePreprocessingError):
        preprocess_image(txt_file, processor)

    # Corrupted image file with valid extension
    corrupted_jpg = tmp_path / "corrupted.jpg"
    corrupted_jpg.write_bytes(b"not-valid-jpeg-bytes-123456")
    with pytest.raises(ImagePreprocessingError):
        preprocess_image(corrupted_jpg, processor)

    # Invalid Python type
    with pytest.raises(ImagePreprocessingError):
        preprocess_image(12345, processor)  # type: ignore[arg-type]


def test_cpu_inference_works():
    """7. Verify explicit CPU inference works end to end."""
    img = _create_sample_rgb_image()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = predict_image(img, device="cpu")

    assert result["device"] == "cpu"
    assert result["predicted_category"] in EXPECTED_DISPLAY_CATEGORIES
    assert math.isclose(sum(result["class_probabilities"].values()), 1.0, abs_tol=1e-4)


def test_cuda_inference_works_when_available():
    """8. Verify CUDA inference when GPU is available; otherwise check graceful handling."""
    if not torch.cuda.is_available():
        with pytest.raises(ModelLoadError):
            load_model(MODEL_ID, device="cuda")
        pytest.skip("CUDA is not available on this machine.")

    img = _create_sample_rgb_image()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = predict_image(img, device="cuda")

    assert result["device"].startswith("cuda")
    assert result["predicted_category"] in EXPECTED_DISPLAY_CATEGORIES
    assert math.isclose(sum(result["class_probabilities"].values()), 1.0, abs_tol=1e-4)


def test_unknown_labels_are_rejected():
    """Ensure unknown model labels fail validation instead of being silently mapped."""
    bad_model = SimpleNamespace(
        config=SimpleNamespace(
            id2label={
                0: "cardboard",
                1: "glass",
                2: "metal",
                3: "paper",
                4: "plastic",
                5: "organic_unknown",
            },
            num_labels=6,
        )
    )
    with pytest.raises(ModelLoadError):
        validate_model_config(bad_model)


def test_low_confidence_warning_emitted(loaded_bundle):
    """Ensure low-confidence predictions emit a warning and set warning metadata."""
    model, processor, device = loaded_bundle
    img = _create_sample_rgb_image()

    with pytest.warns(UserWarning, match="Low confidence prediction"):
        result = predict_image(
            img,
            model=model,
            processor=processor,
            device=device,
            confidence_threshold=1.0,
        )

    assert result["is_low_confidence"] is True
    assert result["warning"] is not None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
