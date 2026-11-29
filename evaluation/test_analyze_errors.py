"""Unit tests for Phase 3, Step 1 misclassification analysis (`evaluation/analyze_errors.py`)."""

import csv
import math
from pathlib import Path

import pytest
from PIL import Image

from evaluation.analyze_errors import (
    CLASS_ERROR_CSV_COLUMNS,
    MISCLASSIFIED_CSV_COLUMNS,
    OOD_ERROR_CSV_COLUMNS,
    analyze_class_errors,
    analyze_ood_errors,
    compute_confused_pairs,
    extract_misclassified_rows,
    run_misclassification_analysis,
    select_representative_misclassified,
)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _create_sample_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="JPEG")


def test_extract_misclassified_and_class_error_analysis():
    """Verify misclassified filtering and per-class error metrics."""
    rows = [
        {"image_path": "a.jpg", "true_label": "cardboard", "predicted_label": "cardboard", "confidence": 0.90, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "b.jpg", "true_label": "cardboard", "predicted_label": "paper", "confidence": 0.80, "inference_time_ms": 11.0, "correct": False},
        {"image_path": "c.jpg", "true_label": "cardboard", "predicted_label": "paper", "confidence": 0.70, "inference_time_ms": 12.0, "correct": False},
        {"image_path": "d.jpg", "true_label": "metal", "predicted_label": "metal", "confidence": 0.95, "inference_time_ms": 13.0, "correct": True},
    ]

    wrong = extract_misclassified_rows(rows)
    assert len(wrong) == 2
    assert list(wrong[0].keys()) == MISCLASSIFIED_CSV_COLUMNS
    assert [w["image_path"] for w in wrong] == ["b.jpg", "c.jpg"]

    class_summary = analyze_class_errors(rows)
    by_cls = {r["true_label"]: r for r in class_summary}

    cb = by_cls["cardboard"]
    assert cb["total_predictions"] == 3
    assert cb["correct_predictions"] == 1
    assert cb["incorrect_predictions"] == 2
    assert cb["most_frequent_incorrect_predicted_class"] == "paper"
    assert cb["most_frequent_incorrect_count"] == 2
    assert math.isclose(cb["avg_confidence_correct"], 0.90, rel_tol=1e-6)
    assert math.isclose(cb["avg_confidence_incorrect"], 0.75, rel_tol=1e-6)

    mt = by_cls["metal"]
    assert mt["incorrect_predictions"] == 0
    assert mt["most_frequent_incorrect_predicted_class"] == "None"
    assert mt["avg_confidence_incorrect"] == ""

    pairs = compute_confused_pairs(wrong)
    assert pairs == [("cardboard", "paper", 2)]


def test_ood_error_analysis_metrics():
    """Verify OOD top predicted class, average confidence, and threshold percentages."""
    ood_rows = [
        {"image_path": "f1.jpg", "ood_category": "Food Organics", "predicted_label": "paper", "confidence": 0.95, "inference_time_ms": 10.0, "confident_prediction": True},
        {"image_path": "f2.jpg", "ood_category": "Food Organics", "predicted_label": "paper", "confidence": 0.85, "inference_time_ms": 10.0, "confident_prediction": True},
        {"image_path": "f3.jpg", "ood_category": "Food Organics", "predicted_label": "metal", "confidence": 0.65, "inference_time_ms": 10.0, "confident_prediction": True},
        {"image_path": "f4.jpg", "ood_category": "Food Organics", "predicted_label": "glass", "confidence": 0.45, "inference_time_ms": 10.0, "confident_prediction": False},
    ]

    summary = analyze_ood_errors(ood_rows)
    assert len(summary) == 1
    row = summary[0]
    assert row["ood_category"] == "Food Organics"
    assert row["total_samples"] == 4
    assert row["most_frequent_predicted_label"] == "paper"
    assert row["most_frequent_predicted_count"] == 2
    assert math.isclose(row["avg_confidence"], 0.725, rel_tol=1e-6)
    assert math.isclose(row["pct_conf_ge_0_60"], 75.0, rel_tol=1e-6)
    assert math.isclose(row["pct_conf_ge_0_80"], 50.0, rel_tol=1e-6)
    assert math.isclose(row["pct_conf_ge_0_90"], 25.0, rel_tol=1e-6)


def test_reproducible_gallery_selection_and_end_to_end_outputs(tmp_path):
    """Verify reproducible gallery sampling and creation of all 6 Step 1 output artifacts."""
    dataset_dir = tmp_path / "dataset"
    results_dir = tmp_path / "results"

    pred_rows = []
    classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    for idx, cls in enumerate(classes):
        for j in range(4):
            rel = f"{cls}/{cls}_{j}.jpg"
            _create_sample_image(dataset_dir / rel, color=(40 * idx % 255, 60 * j % 255, 120))
            is_correct = j == 0
            pred_lbl = cls if is_correct else classes[(idx + 1) % len(classes)]
            pred_rows.append(
                {
                    "image_path": rel,
                    "true_label": cls,
                    "predicted_label": pred_lbl,
                    "confidence": 0.85 if is_correct else 0.78,
                    "inference_time_ms": 12.5,
                    "correct": is_correct,
                }
            )

    ood_rows = [
        {"image_path": "ood/veg_1.jpg", "ood_category": "Vegetation", "predicted_label": "paper", "confidence": 0.92, "inference_time_ms": 11.0, "confident_prediction": True},
        {"image_path": "ood/veg_2.jpg", "ood_category": "Vegetation", "predicted_label": "paper", "confidence": 0.55, "inference_time_ms": 11.0, "confident_prediction": False},
    ]

    _write_csv(
        results_dir / "predictions.csv",
        ["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        pred_rows,
    )
    _write_csv(
        results_dir / "ood_predictions.csv",
        ["image_path", "ood_category", "predicted_label", "confidence", "inference_time_ms", "confident_prediction"],
        ood_rows,
    )

    # Gallery reproducibility check
    wrong = extract_misclassified_rows(pred_rows)
    sel_a = select_representative_misclassified(wrong, max_images=12, random_state=42)
    sel_b = select_representative_misclassified(wrong, max_images=12, random_state=42)
    assert sel_a == sel_b
    assert len(sel_a) == 12
    assert len({r["true_label"] for r in sel_a}) == 6

    outputs = run_misclassification_analysis(
        results_dir=results_dir,
        dataset_dir=dataset_dir,
        max_gallery_images=12,
        random_state=42,
    )

    for artifact_path in outputs.values():
        assert artifact_path.exists() and artifact_path.stat().st_size > 0

    with outputs["misclassified_images_csv"].open("r", encoding="utf-8") as handle:
        mis_reader = list(csv.DictReader(handle))
    assert list(mis_reader[0].keys()) == MISCLASSIFIED_CSV_COLUMNS
    assert len(mis_reader) == 18

    with outputs["class_error_analysis_csv"].open("r", encoding="utf-8") as handle:
        cls_reader = list(csv.DictReader(handle))
    assert list(cls_reader[0].keys()) == CLASS_ERROR_CSV_COLUMNS
    assert len(cls_reader) == 6

    with outputs["ood_error_analysis_csv"].open("r", encoding="utf-8") as handle:
        ood_reader = list(csv.DictReader(handle))
    assert list(ood_reader[0].keys()) == OOD_ERROR_CSV_COLUMNS
    assert len(ood_reader) == 1
