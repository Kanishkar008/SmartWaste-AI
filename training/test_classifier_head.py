"""Unit tests for `training/classifier_head.py`."""

import pytest
import torch

from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FIVE_CLASS_LABEL2ID,
    FiveClassWasteHead,
)


def test_five_class_head_shapes_and_label_order():
    """Verify exact 5-class label order and (B, 768) -> (B, 5) shapes."""
    assert FIVE_CLASS_ID2LABEL == {
        0: "cardboard",
        1: "glass",
        2: "metal",
        3: "paper",
        4: "plastic",
    }
    assert FIVE_CLASS_LABEL2ID == {
        "cardboard": 0,
        "glass": 1,
        "metal": 2,
        "paper": 3,
        "plastic": 4,
    }

    head = FiveClassWasteHead(seed=42)
    head.eval()
    x = torch.randn(4, EXPECTED_INPUT_DIM)
    with torch.inference_mode():
        logits = head(x)

    assert logits.shape == (4, 5)
    assert logits.dtype == torch.float32


def test_five_class_head_input_validation():
    """Verify invalid dimensions, types, empty batches, and dtypes raise errors."""
    head = FiveClassWasteHead(seed=42)

    with pytest.raises(TypeError):
        head([[0.1] * 768])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="floating-point"):
        head(torch.zeros((2, 768), dtype=torch.long))

    with pytest.raises(ValueError, match="2D features tensor"):
        head(torch.randn(768))

    with pytest.raises(ValueError, match="positive"):
        head(torch.randn(0, 768))

    with pytest.raises(ValueError, match="feature dimension 768"):
        head(torch.randn(2, 512))


def test_five_class_head_reproducible_initialization():
    """Verify identical seed produces identical initial parameters."""
    head_a = FiveClassWasteHead(seed=42)
    head_b = FiveClassWasteHead(seed=42)

    for (na, pa), (nb, pb) in zip(head_a.named_parameters(), head_b.named_parameters()):
        assert na == nb
        assert torch.equal(pa, pb)
