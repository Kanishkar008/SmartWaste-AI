"""Unit tests for `training/extract_features.py` using synthetic tensors and temp fixtures."""

import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from PIL import Image

from training.classifier_head import FIVE_CLASS_LABEL2ID
from training.extract_features import (
    InsufficientMemoryError,
    check_system_memory,
    extract_mean_pooled_batch,
    extract_split_features,
    load_manifest_records,
    prepare_frozen_vision_backbone,
    run_feature_extraction,
    run_pilot_feature_extraction,
    select_stratified_pilot_records,
    validate_manifests_disjoint,
)


class _DummyVisionModel(nn.Module):
    """Lightweight synthetic vision backbone matching SiglipVisionTransformer output."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 768)

    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        # Build deterministic patch tokens (B, 196, 768) whose mean reflects image RGB mean
        mean_rgb = pixel_values.mean(dim=(2, 3))  # (B, 3)
        token_vec = self.proj(mean_rgb).unsqueeze(1).expand(b, 196, 768).contiguous()
        # Deliberately poison pooler_output with 999.0 to prove it is NOT used
        poisoned_pooler = torch.full((b, 768), 999.0)
        return SimpleNamespace(last_hidden_state=token_vec, pooler_output=poisoned_pooler)


class _DummyFullModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _DummyVisionModel()
        self.classifier = nn.Linear(768, 6)


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        tensors = []
        for im in images:
            arr = torch.tensor(list(im.getdata()), dtype=torch.float32).view(im.height, im.width, 3)
            arr = arr.permute(2, 0, 1) / 255.0
            tensors.append(arr)
        return {"pixel_values": torch.stack(tensors, dim=0)}


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "absolute_path", "label", "original_category", "split", "group_id", "sha256"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _create_tiny_images(root: Path, split: str, classes: list[str]) -> list[dict]:
    rows = []
    for idx, cls in enumerate(classes):
        img_path = root / split / f"{cls}_{idx}.jpg"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), color=(20 * idx % 255, 100, 150)).save(img_path, format="JPEG")
        rows.append(
            {
                "image_path": str(img_path),
                "absolute_path": str(img_path.resolve()).lower(),
                "label": cls,
                "original_category": cls.capitalize(),
                "split": split,
                "group_id": idx,
                "sha256": f"hash_{split}_{idx}",
            }
        )
    return rows


def test_backbone_frozen_and_mean_pooling_ignores_pooler_output():
    """Verify backbone freezes completely and mean pooling uses last_hidden_state only."""
    full_model = _DummyFullModel()
    vision_model = prepare_frozen_vision_backbone(full_model)

    assert not full_model.training
    assert not vision_model.training
    assert all(not p.requires_grad for p in vision_model.parameters())
    assert all(not p.requires_grad for p in full_model.parameters())

    pixel_values = torch.zeros((2, 3, 224, 224))
    with torch.inference_mode():
        direct_out = vision_model(pixel_values=pixel_values)
        expected = torch.mean(direct_out.last_hidden_state, dim=1)

    extracted = extract_mean_pooled_batch(vision_model, pixel_values)
    assert extracted.shape == (2, 768)
    assert torch.allclose(extracted, expected)
    assert not torch.allclose(extracted, direct_out.pooler_output)


def test_rejects_test_paths_overlap_and_unsafe_batch_size(tmp_path):
    """Verify manifest overlap, test leakage paths, and batch_size > 4 are rejected."""
    train_rows = _create_tiny_images(tmp_path, "train", ["cardboard", "glass"])
    val_rows = _create_tiny_images(tmp_path, "validation", ["metal", "paper"])

    train_csv = tmp_path / "train_manifest.csv"
    val_csv = tmp_path / "validation_manifest.csv"
    _write_manifest(train_csv, train_rows)
    _write_manifest(val_csv, val_rows)

    tr = load_manifest_records(train_csv, expected_split="train")
    va = load_manifest_records(val_csv, expected_split="validation")

    # Reject if a test path matches a train/val path
    leaked_test_paths = {tr[0]["absolute_path"]}
    with pytest.raises(ValueError, match="Held-out test leakage"):
        validate_manifests_disjoint(tr, va, test_paths=leaked_test_paths)

    # Reject if train and val share a path
    with pytest.raises(ValueError, match="both train and validation"):
        validate_manifests_disjoint(tr, tr, test_paths=set())

    # Reject batch_size > 4
    vision_model = prepare_frozen_vision_backbone(_DummyFullModel())
    with pytest.raises(ValueError, match="batch_size"):
        extract_split_features(
            split_name="train",
            records=tr,
            vision_model=vision_model,
            processor=_DummyProcessor(),
            cache_dir=tmp_path / "cache",
            batch_size=8,
            show_progress=False,
        )


def test_incremental_extraction_label_alignment_and_resume(tmp_path):
    """Verify incremental chunk saving, resume safety, and no auto-deletion."""
    classes = ["cardboard", "glass", "metal", "paper", "plastic"]
    train_rows = _create_tiny_images(tmp_path, "train", classes)
    val_rows = _create_tiny_images(tmp_path, "validation", classes)

    train_csv = tmp_path / "train_manifest.csv"
    val_csv = tmp_path / "validation_manifest.csv"
    test_csv = tmp_path / "five_class_predictions.csv"
    _write_manifest(train_csv, train_rows)
    _write_manifest(val_csv, val_rows)
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(tmp_path / "held_out_only.jpg"),
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.9",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    dummy_model = _DummyFullModel()
    dummy_proc = _DummyProcessor()
    cache_dir = tmp_path / "cache"

    with patch("training.extract_features.load_model", return_value=(dummy_model, dummy_proc, torch.device("cpu"))):
        outputs = run_feature_extraction(
            train_manifest=train_csv,
            val_manifest=val_csv,
            test_csv_path=test_csv,
            cache_dir=cache_dir,
            batch_size=2,
            num_threads=2,
            resume=False,
            show_progress=False,
        )

    train_bundle = torch.load(outputs["train_cache"], map_location="cpu", weights_only=True)
    val_bundle = torch.load(outputs["validation_cache"], map_location="cpu", weights_only=True)

    assert train_bundle["features"].shape == (5, 768)
    assert val_bundle["features"].shape == (5, 768)
    assert train_bundle["labels"].tolist() == [FIVE_CLASS_LABEL2ID[c] for c in classes]
    assert val_bundle["labels"].tolist() == [FIVE_CLASS_LABEL2ID[c] for c in classes]
    assert (cache_dir / "train_cache_metadata.json").exists()
    assert (cache_dir / "validation_cache_metadata.json").exists()
    # Chunks for 5 items at batch_size=2 -> 3 incremental chunk files
    assert len(list((cache_dir / "train_chunks").glob("chunk_*.pt"))) == 3

    # Refuses to overwrite existing cache automatically when resume=False
    with patch("training.extract_features.load_model", return_value=(dummy_model, dummy_proc, torch.device("cpu"))):
        with pytest.raises(FileExistsError):
            run_feature_extraction(
                train_manifest=train_csv,
                val_manifest=val_csv,
                test_csv_path=test_csv,
                cache_dir=cache_dir,
                batch_size=2,
                resume=False,
                show_progress=False,
            )

    # Simulate interrupted extraction by removing final cache and last chunk, then resume=True
    (cache_dir / "train_features.pt").unlink()
    (cache_dir / "train_chunks" / "chunk_00002.pt").unlink()
    vision_model = prepare_frozen_vision_backbone(dummy_model)
    tr_records = load_manifest_records(train_csv, expected_split="train")

    with pytest.raises(FileExistsError, match="--resume"):
        extract_split_features(
            split_name="train",
            records=tr_records,
            vision_model=vision_model,
            processor=dummy_proc,
            cache_dir=cache_dir,
            batch_size=2,
            resume=False,
            show_progress=False,
        )

    resumed_path = extract_split_features(
        split_name="train",
        records=tr_records,
        vision_model=vision_model,
        processor=dummy_proc,
        cache_dir=cache_dir,
        batch_size=2,
        resume=True,
        show_progress=False,
    )
    resumed_bundle = torch.load(resumed_path, map_location="cpu", weights_only=True)
    assert torch.allclose(resumed_bundle["features"], train_bundle["features"])


def test_memory_warning_triggers_on_low_ram():
    """Verify low-RAM check emits ResourceWarning when available memory is below threshold."""
    with patch("training.extract_features.get_available_ram_gb", return_value=0.75):
        with pytest.warns(ResourceWarning, match="Low available system RAM"):
            avail = check_system_memory(min_ram_gb=1.5)
        assert avail == 0.75


def test_pilot_stratified_sampling_isolation_test_exclusion_and_ram_abort(tmp_path):
    """Verify pilot sampling (50+20=70), cache isolation, test exclusion, and RAM abort."""
    classes = ["cardboard", "glass", "metal", "paper", "plastic"]
    train_rows = []
    val_rows = []
    # 12 per class in train (60 total -> sample 10/class = 50), 6 per class in val (30 -> sample 4/class = 20)
    for cls in classes:
        for i in range(12):
            p = tmp_path / "imgs" / "train" / f"{cls}_{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(30, 80, 140)).save(p, format="JPEG")
            train_rows.append(
                {
                    "image_path": str(p),
                    "absolute_path": str(p.resolve()).lower(),
                    "label": cls,
                    "original_category": cls.capitalize(),
                    "split": "train",
                    "group_id": len(train_rows),
                    "sha256": f"tr_{cls}_{i}",
                }
            )
        for i in range(6):
            p = tmp_path / "imgs" / "validation" / f"{cls}_{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(60, 120, 180)).save(p, format="JPEG")
            val_rows.append(
                {
                    "image_path": str(p),
                    "absolute_path": str(p.resolve()).lower(),
                    "label": cls,
                    "original_category": cls.capitalize(),
                    "split": "validation",
                    "group_id": 1000 + len(val_rows),
                    "sha256": f"va_{cls}_{i}",
                }
            )

    train_csv = tmp_path / "train_manifest.csv"
    val_csv = tmp_path / "validation_manifest.csv"
    test_csv = tmp_path / "five_class_predictions.csv"
    _write_manifest(train_csv, train_rows)
    _write_manifest(val_csv, val_rows)
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(tmp_path / "held_out_test.jpg"),
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.95",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    # Reproducible pilot sampling check
    tr_records = load_manifest_records(train_csv, expected_split="train")
    samp_a = select_stratified_pilot_records(tr_records, per_class_count=10, seed=42)
    samp_b = select_stratified_pilot_records(tr_records, per_class_count=10, seed=42)
    assert len(samp_a) == 50
    assert samp_a == samp_b

    prod_cache = tmp_path / "cache"
    pilot_cache = tmp_path / "pilot_cache"

    # Pilot must refuse writing into production cache directory
    with pytest.raises(ValueError, match="separate from production"):
        run_pilot_feature_extraction(
            train_manifest=train_csv,
            val_manifest=val_csv,
            test_csv_path=test_csv,
            pilot_cache_dir=prod_cache,
            production_cache_dir=prod_cache,
            show_progress=False,
        )

    # Pilot must abort before loading model if available RAM < 1.5 GB
    with patch("training.extract_features.get_available_ram_gb", return_value=1.10):
        with patch("training.extract_features.load_model") as mock_load:
            with pytest.raises(InsufficientMemoryError, match="below the safety threshold"):
                run_pilot_feature_extraction(
                    train_manifest=train_csv,
                    val_manifest=val_csv,
                    test_csv_path=test_csv,
                    pilot_cache_dir=pilot_cache,
                    production_cache_dir=prod_cache,
                    show_progress=False,
                )
            mock_load.assert_not_called()
            assert (pilot_cache / "pilot_report.txt").exists()

    # Clean pilot run in fresh pilot_cache directory with mocked model
    pilot_cache_ok = tmp_path / "pilot_cache_ok"
    dummy_model = _DummyFullModel()
    dummy_proc = _DummyProcessor()
    with (
        patch("training.extract_features.get_available_ram_gb", return_value=3.00),
        patch("training.extract_features.load_model", return_value=(dummy_model, dummy_proc, torch.device("cpu"))),
    ):
        res = run_pilot_feature_extraction(
            train_manifest=train_csv,
            val_manifest=val_csv,
            test_csv_path=test_csv,
            pilot_cache_dir=pilot_cache_ok,
            production_cache_dir=prod_cache,
            seed=42,
            batch_size=2,
            num_threads=4,
            show_progress=False,
        )

    assert not prod_cache.exists()
    assert res["validation_summary"]["all_passed"] is True
    assert res["validation_summary"]["train_shape"] == (50, 768)
    assert res["validation_summary"]["val_shape"] == (20, 768)
    assert res["pilot_report"].exists()
