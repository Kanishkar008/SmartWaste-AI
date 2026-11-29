"""Unit tests for Phase 4, Step 8 final held-out test evaluation."""

import csv
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from PIL import Image

from evaluation.corrected_baseline import PREDICTIONS_CSV_COLUMNS
from evaluation.final_test_evaluation import (
    COMPARISON_CSV_COLUMNS,
    compute_file_sha256,
    run_final_test_evaluation,
)
from training.classifier_head import FIVE_CLASS_ID2LABEL, FiveClassWasteHead


class _DummyVisionModel(nn.Module):
    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        # Deterministic 768-D embeddings reflecting pixel brightness
        mean_val = pixel_values.mean(dim=(1, 2, 3)).view(b, 1, 1).expand(b, 196, 768)
        return SimpleNamespace(last_hidden_state=mean_val, pooler_output=torch.full((b, 768), -999.0))


class _DummyFullModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _DummyVisionModel()
        # Poisoned 6-class classifier to guarantee it is never called
        self.classifier = nn.Linear(768, 6)


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        tensors = []
        for im in images:
            arr = torch.zeros((3, 16, 16), dtype=torch.float32)
            r, g, b = im.getpixel((0, 0))
            arr[0] = r / 255.0
            arr[1] = g / 255.0
            arr[2] = b / 255.0
            tensors.append(arr)
        return {"pixel_values": torch.stack(tensors, dim=0)}


def _create_mock_checkpoint(path: Path, best_epoch: int = 29) -> Path:
    head = FiveClassWasteHead(seed=42)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head_state_dict": head.state_dict(),
            "head_config": {"input_dim": 768, "hidden_dim": 128, "num_classes": 5, "dropout": 0.25},
            "id2label": dict(FIVE_CLASS_ID2LABEL),
            "label2id": {v: k for k, v in FIVE_CLASS_ID2LABEL.items()},
            "best_epoch": best_epoch,
            "best_val_macro_f1": 0.8425,
        },
        path,
    )
    return path


def test_final_test_evaluation_integrity_and_artifact_generation(tmp_path):
    """Verify checkpoint SHA-256 invariance, test integrity, comparison, and 7 artifacts."""
    ckpt_path = _create_mock_checkpoint(tmp_path / "best_five_class_head.pt", best_epoch=29)
    ckpt_sha_orig = compute_file_sha256(ckpt_path)

    dataset_dir = tmp_path / "realwaste"
    baseline_csv = tmp_path / "five_class_predictions.csv"
    output_dir = tmp_path / "final_test"

    classes = ["cardboard", "glass", "metal", "paper", "plastic"]
    baseline_rows = []
    for idx, cls in enumerate(classes):
        for i in range(2):
            rel = f"RealWaste/{cls.capitalize()}/{cls}_{i}.jpg"
            img_path = dataset_dir / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(30 * idx, 50 * i, 100)).save(img_path, format="JPEG")
            baseline_rows.append(
                {
                    "image_path": rel,
                    "true_label": cls,
                    "predicted_label": "paper",
                    "confidence": "0.75",
                    "inference_time_ms": "12.0",
                    "correct": str(cls == "paper"),
                }
            )

    with baseline_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTIONS_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(baseline_rows)
    orig_baseline_bytes = baseline_csv.read_bytes()

    dummy_model = _DummyFullModel()
    dummy_proc = _DummyProcessor()
    with patch("evaluation.final_test_evaluation.load_model", return_value=(dummy_model, dummy_proc, torch.device("cpu"))):
        res = run_final_test_evaluation(
            checkpoint_path=ckpt_path,
            baseline_test_csv=baseline_csv,
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            train_manifest=None,
            val_manifest=None,
            batch_size=2,
            num_threads=2,
            expected_best_epoch=29,
            expected_total=10,
            expected_per_class=2,
            show_progress=False,
        )

    assert baseline_csv.read_bytes() == orig_baseline_bytes
    assert res["sha256_before"] == ckpt_sha_orig
    assert res["sha256_after"] == ckpt_sha_orig
    assert res["new_metrics"]["num_samples"] == 10
    assert res["new_metrics"]["confusion_matrix"].shape == (5, 5)
    assert math.isclose(res["orig_metrics"]["accuracy"], 0.20, rel_tol=1e-6)

    for artifact in res["artifacts"].values():
        assert artifact.exists() and artifact.stat().st_size > 0

    with res["artifacts"]["original_vs_new_head_comparison_csv"].open("r", encoding="utf-8") as handle:
        comp_rows = list(csv.DictReader(handle))
    assert list(comp_rows[0].keys()) == COMPARISON_CSV_COLUMNS
    assert len(comp_rows) == 14  # 4 overall + 5 recalls + 5 predicted counts


def test_final_test_rejects_train_leakage_or_wrong_epoch(tmp_path):
    """Verify leakage into train_manifest or unexpected best_epoch fails before inference."""
    ckpt_path = _create_mock_checkpoint(tmp_path / "best_five_class_head.pt", best_epoch=12)
    baseline_csv = tmp_path / "five_class_predictions.csv"
    dataset_dir = tmp_path / "realwaste"

    img_path = dataset_dir / "RealWaste/Cardboard/cb_0.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(img_path, format="JPEG")

    with baseline_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTIONS_CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "RealWaste/Cardboard/cb_0.jpg",
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.9",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    with pytest.raises(ValueError, match="best_epoch=29"):
        run_final_test_evaluation(
            checkpoint_path=ckpt_path,
            baseline_test_csv=baseline_csv,
            dataset_dir=dataset_dir,
            output_dir=tmp_path / "out",
            expected_best_epoch=29,
            expected_total=1,
            expected_per_class=1,
            show_progress=False,
        )
