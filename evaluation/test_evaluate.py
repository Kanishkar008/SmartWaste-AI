"""Unit tests for Phase 2 evaluation module (`evaluation/evaluate.py`)."""

import csv
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from config import EXPECTED_CATEGORIES
from evaluation.evaluate import (
    CLOSED_SET_MAPPING,
    OOD_CATEGORIES,
    PREDICTIONS_CSV_COLUMNS,
    collect_and_validate_images,
    compute_closed_set_metrics,
    evaluate_closed_set,
    evaluate_ood_categories,
    find_category_directories,
    run_evaluation,
    sample_balanced_images,
    save_confusion_matrix_plot,
    write_csv,
)


def _write_dummy_image(path: Path, color: tuple[int, int, int] = (120, 140, 160)) -> None:
    """Create a small valid RGB JPEG on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path, format="JPEG")


def _create_synthetic_realwaste(root: Path, per_class_count: int = 5) -> Path:
    """Create a synthetic 9-category RealWaste directory layout (nested subfolders too)."""
    base = root / "RealWaste"
    all_categories = list(CLOSED_SET_MAPPING.keys()) + list(OOD_CATEGORIES)
    for cat in all_categories:
        for idx in range(per_class_count):
            # Place one image inside a nested subfolder to verify recursive scanning
            sub = base / cat / ("nested" if idx == 0 else "")
            _write_dummy_image(sub / f"{cat.replace(' ', '_')}_{idx}.jpg")
    return root


def test_recursive_folder_discovery_and_readability_validation(tmp_path):
    """Verify recursive discovery finds all 9 folders and logs corrupted images."""
    dataset_root = _create_synthetic_realwaste(tmp_path, per_class_count=3)
    # Add an unreadable/corrupted file inside Cardboard
    corrupted = dataset_root / "RealWaste" / "Cardboard" / "corrupted.jpg"
    corrupted.write_bytes(b"corrupted-not-a-jpeg")

    closed_dirs = find_category_directories(dataset_root, CLOSED_SET_MAPPING.keys())
    ood_dirs = find_category_directories(dataset_root, OOD_CATEGORIES)
    assert set(closed_dirs.keys()) == set(CLOSED_SET_MAPPING.keys())
    assert set(ood_dirs.keys()) == set(OOD_CATEGORIES)

    readable, failed, counts = collect_and_validate_images(closed_dirs, dataset_root=dataset_root)
    assert counts["Cardboard"]["total_files"] == 4
    assert counts["Cardboard"]["readable_files"] == 3
    assert counts["Cardboard"]["failed_files"] == 1
    assert len(readable["Cardboard"]) == 3
    assert len(failed) == 1
    assert failed[0]["category"] == "Cardboard"
    assert "corrupted.jpg" in failed[0]["image_path"]


def test_reproducible_balanced_sampling_and_no_duplication(tmp_path):
    """Verify sampling is deterministic for random_state=42 and never duplicates images."""
    dataset_root = _create_synthetic_realwaste(tmp_path, per_class_count=6)
    closed_dirs = find_category_directories(dataset_root, CLOSED_SET_MAPPING.keys())
    readable, _, _ = collect_and_validate_images(closed_dirs, dataset_root=dataset_root)

    sample_a = sample_balanced_images(readable, samples_per_class=4, random_state=42, dataset_root=dataset_root)
    sample_b = sample_balanced_images(readable, samples_per_class=4, random_state=42, dataset_root=dataset_root)

    for cat in CLOSED_SET_MAPPING:
        assert len(sample_a[cat]) == 4
        assert len(set(sample_a[cat])) == 4
        assert sample_a[cat] == sample_b[cat]

    # Must raise ValueError rather than duplicating images when fewer than requested exist
    with pytest.raises(ValueError, match="Refusing to duplicate"):
        sample_balanced_images(readable, samples_per_class=10, random_state=42, dataset_root=dataset_root)


def test_metrics_calculation_and_csv_artifacts(tmp_path):
    """Verify metric calculation, predictions.csv schema, and confusion_matrix.png generation."""
    rows = [
        {"image_path": "a.jpg", "true_label": "cardboard", "predicted_label": "cardboard", "confidence": 0.90, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "b.jpg", "true_label": "glass", "predicted_label": "glass", "confidence": 0.80, "inference_time_ms": 12.0, "correct": True},
        {"image_path": "c.jpg", "true_label": "metal", "predicted_label": "plastic", "confidence": 0.70, "inference_time_ms": 14.0, "correct": False},
        {"image_path": "d.jpg", "true_label": "paper", "predicted_label": "paper", "confidence": 0.50, "inference_time_ms": 11.0, "correct": True},
        {"image_path": "e.jpg", "true_label": "plastic", "predicted_label": "plastic", "confidence": 0.85, "inference_time_ms": 9.0, "correct": True},
        {"image_path": "f.jpg", "true_label": "trash", "predicted_label": "trash", "confidence": 0.75, "inference_time_ms": 13.0, "correct": True},
    ]

    metrics = compute_closed_set_metrics(rows, labels=EXPECTED_CATEGORIES, confidence_threshold=0.60)
    assert math.isclose(metrics["accuracy"], 5.0 / 6.0, rel_tol=1e-6)
    assert metrics["num_correct"] == 5
    assert metrics["num_samples"] == 6
    assert metrics["low_confidence_count"] == 1
    assert metrics["confusion_matrix"].shape == (6, 6)
    assert int(metrics["confusion_matrix"].sum()) == 6

    csv_path = tmp_path / "predictions.csv"
    write_csv(rows, PREDICTIONS_CSV_COLUMNS, csv_path)
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = list(csv.DictReader(handle))
    assert list(reader[0].keys()) == PREDICTIONS_CSV_COLUMNS
    assert len(reader) == 6

    cm_path = tmp_path / "confusion_matrix.png"
    save_confusion_matrix_plot(metrics["confusion_matrix"], labels=EXPECTED_CATEGORIES, output_path=cm_path, accuracy=metrics["accuracy"])
    assert cm_path.exists() and cm_path.stat().st_size > 0


def test_end_to_end_evaluation_pipeline_with_mocked_model(tmp_path):
    """Verify full closed-set + OOD evaluation orchestration without altering 6-class accuracy."""
    dataset_root = _create_synthetic_realwaste(tmp_path / "dataset", per_class_count=3)
    results_dir = tmp_path / "results"

    def fake_predict(image_input, model=None, processor=None, device=None, confidence_threshold=0.60):
        name = Path(image_input).name.lower()
        if "miscellaneous" in name:
            pred = "Trash"
            conf = 0.88
        elif "cardboard" in name:
            pred = "Cardboard"
            conf = 0.91
        elif "food_organics" in name:
            pred = "Paper"
            conf = 0.82
        else:
            pred = "Plastic"
            conf = 0.76
        return {
            "predicted_category": pred,
            "predicted_class_id": 0,
            "confidence": conf,
            "confidence_threshold": confidence_threshold,
            "is_low_confidence": conf < confidence_threshold,
            "warning": None,
            "class_probabilities": {pred: conf},
            "inference_time_ms": 15.0,
            "device": "cpu",
        }

    with (
        patch("evaluation.evaluate.load_model", return_value=("fake_model", "fake_proc", "cpu")),
        patch("evaluation.evaluate.preprocess_image", return_value={"pixel_values": np.zeros((1, 3, 224, 224))}),
        patch("evaluation.evaluate.predict_image", side_effect=fake_predict),
    ):
        outputs = run_evaluation(
            dataset_dir=dataset_root,
            results_dir=results_dir,
            samples_per_class=2,
            ood_samples_per_class=2,
            random_state=42,
            show_progress=False,
        )

    # 6 classes * 2 = 12 closed-set samples; only Cardboard (2), Miscellaneous->trash (2), Plastic (2) match = 6/12
    assert outputs["metrics"]["num_samples"] == 12
    assert outputs["metrics"]["num_correct"] == 6
    assert math.isclose(outputs["metrics"]["accuracy"], 0.5, rel_tol=1e-6)

    # 3 OOD classes * 2 = 6 OOD samples; all confident (>= 0.60) and excluded from closed-set accuracy
    assert outputs["ood_summary"]["total_samples"] == 6
    assert outputs["ood_summary"]["confident_count_ge_threshold"] == 6
    assert outputs["predictions_csv"].exists()
    assert outputs["ood_predictions_csv"].exists()
    assert outputs["classification_report"].exists()
    assert outputs["confusion_matrix_png"].exists()
