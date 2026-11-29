"""Dedicated pytest suite for the separate five-class inference pipeline (Phase 6, Step 2)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from config import EXPECTED_CATEGORIES, MODEL_ID
from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FIVE_CLASS_LABEL2ID,
    FiveClassWasteHead,
)
from utils.five_class_prediction import (
    DEFAULT_FIVE_CLASS_CHECKPOINT,
    EXPECTED_FIVE_CATEGORIES,
    CheckpointLoadError,
    clear_five_class_cache,
    extract_768d_features,
    load_five_class_head,
    load_five_class_pipeline,
    predict_five_class_image,
)
from utils.preprocessing import ImagePreprocessingError

PROJECT_ROOT = Path(__file__).resolve().parent
LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "ood_detection" / "locked_thresholds.json"
)
SANITIZED_LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "release_sanitized" / "locked_thresholds.json"
)
VALIDATION_MANIFEST_PATH = PROJECT_ROOT / "evaluation" / "results" / "validation_manifest.csv"
EXPECTED_CKPT_SHA256 = "ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64"
EXPECTED_LOCKED_SHA256 = "c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_sample_rgb_image(color: tuple[int, int, int] = (160, 120, 80)) -> Image.Image:
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :] = color
    arr[48:208, 48:208] = (210, 210, 210)
    return Image.fromarray(arr, mode="RGB")


def _create_synthetic_checkpoint(path: Path) -> Path:
    """Create a schema-valid synthetic five-class head checkpoint for checkpoint-less clones."""
    head = FiveClassWasteHead(
        input_dim=EXPECTED_INPUT_DIM,
        hidden_dim=128,
        num_classes=len(FIVE_CLASS_ID2LABEL),
        dropout=0.25,
        seed=42,
    )
    payload = {
        "head_state_dict": head.state_dict(),
        "head_config": {
            "input_dim": EXPECTED_INPUT_DIM,
            "hidden_dim": 128,
            "num_classes": len(FIVE_CLASS_ID2LABEL),
            "dropout": 0.25,
        },
        "id2label": dict(FIVE_CLASS_ID2LABEL),
        "label2id": dict(FIVE_CLASS_LABEL2ID),
        "backbone_model_id": MODEL_ID,
        "pooling": "mean_last_hidden_state",
        "best_epoch": 29,
    }
    torch.save(payload, path)
    return path


@pytest.fixture(scope="module")
def five_class_ckpt_path(tmp_path_factory) -> Path:
    if DEFAULT_FIVE_CLASS_CHECKPOINT.exists():
        return DEFAULT_FIVE_CLASS_CHECKPOINT
    return _create_synthetic_checkpoint(
        tmp_path_factory.mktemp("five_class_ckpt") / "synthetic_five_class_head.pt"
    )


@pytest.fixture(scope="module")
def five_class_bundle(five_class_ckpt_path: Path):
    clear_five_class_cache()
    return load_five_class_pipeline(
        model_id=MODEL_ID,
        checkpoint_path=five_class_ckpt_path,
        device="cpu",
    )


def test_checkpoint_loads_strictly_with_eval_and_frozen_weights(tmp_path: Path) -> None:
    ckpt_path = (
        DEFAULT_FIVE_CLASS_CHECKPOINT
        if DEFAULT_FIVE_CLASS_CHECKPOINT.exists()
        else _create_synthetic_checkpoint(tmp_path / "synthetic_head.pt")
    )
    head, id2label, ckpt = load_five_class_head(ckpt_path, device="cpu")
    assert id2label == FIVE_CLASS_ID2LABEL
    assert list(EXPECTED_FIVE_CATEGORIES) == ["cardboard", "glass", "metal", "paper", "plastic"]
    assert not head.training, "Head must be in eval() mode."
    assert all(not p.requires_grad for p in head.parameters()), "Head parameters must be frozen."
    assert int(ckpt["best_epoch"]) == 29


def test_pipeline_loads_and_reuses_cache_on_cpu(five_class_bundle, five_class_ckpt_path: Path) -> None:
    vision_model, processor, head, id2label, device = five_class_bundle
    assert device.type == "cpu"
    assert processor is not None
    assert id2label == FIVE_CLASS_ID2LABEL
    assert not vision_model.training
    assert not head.training
    assert all(not p.requires_grad for p in vision_model.parameters())

    cached = load_five_class_pipeline(
        model_id=MODEL_ID,
        checkpoint_path=five_class_ckpt_path,
        device="cpu",
    )
    assert cached[0] is vision_model
    assert cached[1] is processor
    assert cached[2] is head


def test_end_to_end_five_class_prediction_and_probabilities(five_class_bundle, tmp_path: Path) -> None:
    vision_model, processor, head, _, device = five_class_bundle
    img = _create_sample_rgb_image()

    # PIL RGB image + RGBA conversion consistency
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_rgb = predict_five_class_image(
            img,
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )
        res_rgba = predict_five_class_image(
            img.convert("RGBA"),
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )

    assert res_rgb["predicted_category"] == res_rgba["predicted_category"]
    assert math.isclose(res_rgb["confidence"], res_rgba["confidence"], rel_tol=1e-6, abs_tol=1e-6)

    probs = res_rgb["class_probabilities"]
    assert set(probs.keys()) == set(EXPECTED_FIVE_CATEGORIES)
    assert len(probs) == 5
    assert "trash" not in probs
    assert res_rgb["logits_shape"] == (1, 5)
    assert math.isclose(res_rgb["probability_sum"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert list(probs.values()) == sorted(probs.values(), reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert res_rgb["predicted_category"] in EXPECTED_FIVE_CATEGORIES
    assert 0 <= res_rgb["predicted_class_id"] < 5
    assert res_rgb["inference_time_ms"] > 0.0
    assert res_rgb["device"] == "cpu"

    # Saved image file path check (uses a real validation sample if present, plus saved PNG)
    png_path = tmp_path / "sample.png"
    img.save(png_path, format="PNG")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_file = predict_five_class_image(
            png_path,
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )
    assert math.isclose(res_file["confidence"], res_rgb["confidence"], rel_tol=1e-6, abs_tol=1e-6)

    if VALIDATION_MANIFEST_PATH.exists():
        with VALIDATION_MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
            first_row = next(csv.DictReader(handle))
        val_img_path = PROJECT_ROOT / first_row["image_path"]
        if val_img_path.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                res_real = predict_five_class_image(val_img_path, device="cpu")
            assert set(res_real["class_probabilities"].keys()) == set(EXPECTED_FIVE_CATEGORIES)
            assert math.isclose(res_real["probability_sum"], 1.0, abs_tol=1e-4)


def test_extract_768d_features_ignores_pooler_and_matches_head(five_class_bundle) -> None:
    vision_model, processor, head, _, _ = five_class_bundle
    # Verify synthetic mock vision_model ignoring pooler_output
    dummy_tokens = torch.arange(1 * 196 * EXPECTED_INPUT_DIM, dtype=torch.float32).reshape(
        1, 196, EXPECTED_INPUT_DIM
    )
    dummy_tokens = dummy_tokens / dummy_tokens.max()
    mock_vision = lambda pixel_values: SimpleNamespace(
        last_hidden_state=dummy_tokens,
        pooler_output=torch.full((1, EXPECTED_INPUT_DIM), 999.0),
    )
    feats = extract_768d_features(mock_vision, torch.zeros((1, 3, 224, 224)))
    assert feats.shape == (1, EXPECTED_INPUT_DIM)
    assert torch.allclose(feats, dummy_tokens.mean(dim=1), atol=1e-6)

    # Confirm real vision_model + mean pool matches predict_five_class_image
    img = _create_sample_rgb_image((70, 150, 210))
    px = processor(images=img, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        real_feats = extract_768d_features(vision_model, px)
        expected_probs = torch.softmax(head(real_feats), dim=-1).squeeze(0).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = predict_five_class_image(img, vision_model=vision_model, processor=processor, head=head, device="cpu")
    for idx, label in FIVE_CLASS_ID2LABEL.items():
        assert math.isclose(out["class_probabilities"][label], expected_probs[idx], rel_tol=1e-6, abs_tol=1e-6)


def test_invalid_images_and_bad_thresholds_raise_clear_errors(five_class_bundle, tmp_path: Path) -> None:
    vision_model, processor, head, _, device = five_class_bundle

    with pytest.raises(FileNotFoundError):
        predict_five_class_image(
            tmp_path / "does_not_exist.jpg",
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )

    txt_file = tmp_path / "bad.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImagePreprocessingError):
        predict_five_class_image(
            txt_file,
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )

    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"corrupted-jpeg-payload")
    with pytest.raises(ImagePreprocessingError):
        predict_five_class_image(
            corrupt_jpg,
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
        )

    with pytest.raises(ValueError, match="confidence_threshold"):
        predict_five_class_image(
            _create_sample_rgb_image(),
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
            confidence_threshold=1.5,
        )


def test_missing_and_incompatible_checkpoints_raise_clear_errors(tmp_path: Path) -> None:
    # 1. Missing checkpoint path
    with pytest.raises(FileNotFoundError):
        load_five_class_head(tmp_path / "missing_head.pt")

    source_ckpt = (
        DEFAULT_FIVE_CLASS_CHECKPOINT
        if DEFAULT_FIVE_CLASS_CHECKPOINT.exists()
        else _create_synthetic_checkpoint(tmp_path / "base_head.pt")
    )
    base_ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=True)

    # 2. Missing required metadata key
    bad_keys = dict(base_ckpt)
    del bad_keys["id2label"]
    p_missing_key = tmp_path / "missing_key.pt"
    torch.save(bad_keys, p_missing_key)
    with pytest.raises(CheckpointLoadError, match="missing required metadata"):
        load_five_class_head(p_missing_key)

    # 3. Wrong class mapping (e.g., 6-class or swapped labels)
    bad_map = dict(base_ckpt, id2label={0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "trash"})
    p_bad_map = tmp_path / "bad_map.pt"
    torch.save(bad_map, p_bad_map)
    with pytest.raises(CheckpointLoadError, match="id2label"):
        load_five_class_head(p_bad_map)

    # 4. Incompatible num_classes in head_config
    bad_cfg = dict(base_ckpt)
    bad_cfg["head_config"] = dict(base_ckpt["head_config"], num_classes=6)
    p_bad_cfg = tmp_path / "bad_cfg.pt"
    torch.save(bad_cfg, p_bad_cfg)
    with pytest.raises(CheckpointLoadError, match="num_classes"):
        load_five_class_head(p_bad_cfg)

    # 5. Incompatible state_dict tensor shape
    bad_sd = dict(base_ckpt)
    broken_weights = dict(base_ckpt["head_state_dict"])
    broken_weights["network.5.weight"] = torch.zeros((6, 128), dtype=torch.float32)
    bad_sd["head_state_dict"] = broken_weights
    p_bad_sd = tmp_path / "bad_sd.pt"
    torch.save(bad_sd, p_bad_sd)
    with pytest.raises(CheckpointLoadError, match="incompatible"):
        load_five_class_head(p_bad_sd)

    # 6. Incompatible pooling metadata
    bad_pool = dict(base_ckpt, pooling="pooler_output")
    p_bad_pool = tmp_path / "bad_pool.pt"
    torch.save(bad_pool, p_bad_pool)
    with pytest.raises(CheckpointLoadError, match="pooling"):
        load_five_class_head(p_bad_pool)


def test_low_confidence_warning_and_existing_artifacts_unchanged(five_class_bundle) -> None:
    vision_model, processor, head, _, device = five_class_bundle
    img = _create_sample_rgb_image()

    with pytest.warns(UserWarning, match="Low confidence prediction"):
        res = predict_five_class_image(
            img,
            vision_model=vision_model,
            processor=processor,
            head=head,
            device=device,
            confidence_threshold=1.0,
        )
    assert res["is_low_confidence"] is True
    assert res["warning"] is not None

    # Existing Phase 1 config must still expose 6 categories (unchanged)
    assert len(EXPECTED_CATEGORIES) == 6
    assert "trash" in EXPECTED_CATEGORIES

    # Checkpoint and locked OOD thresholds remain unmodified (when present locally)
    if DEFAULT_FIVE_CLASS_CHECKPOINT.exists():
        assert _sha256(DEFAULT_FIVE_CLASS_CHECKPOINT) == EXPECTED_CKPT_SHA256
    if SANITIZED_LOCKED_THRESHOLDS_PATH.exists():
        sanitized_payload = json.loads(SANITIZED_LOCKED_THRESHOLDS_PATH.read_text(encoding="utf-8"))
        assert sanitized_payload["checkpoint"]["sha256"] == EXPECTED_CKPT_SHA256
    if LOCKED_THRESHOLDS_PATH.exists():
        assert _sha256(LOCKED_THRESHOLDS_PATH) == EXPECTED_LOCKED_SHA256
