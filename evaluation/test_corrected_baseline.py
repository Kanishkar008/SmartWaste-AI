"""Unit tests for Phase 3, Step 3 corrected five-class evaluation baseline."""

import csv
import math
from pathlib import Path

from evaluation.corrected_baseline import (
    BASELINE_COMPARISON_COLUMNS,
    FIVE_CLASS_METRICS_COLUMNS,
    FIVE_MATERIAL_CLASSES,
    MISC_DIAGNOSTIC_COLUMNS,
    PREDICTIONS_CSV_COLUMNS,
    analyze_miscellaneous_trash_diagnostic,
    compute_metrics_for_labels,
    run_corrected_baseline,
    split_five_class_and_misc_rows,
)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_synthetic_predictions() -> list[dict]:
    """Build 12 rows: 2 per class across 6 classes, including a material->trash error."""
    return [
        # cardboard: 1 correct, 1 wrong (paper)
        {"image_path": "cb_1.jpg", "true_label": "cardboard", "predicted_label": "cardboard", "confidence": 0.90, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "cb_2.jpg", "true_label": "cardboard", "predicted_label": "paper", "confidence": 0.80, "inference_time_ms": 10.0, "correct": False},
        # glass: 2 correct
        {"image_path": "gl_1.jpg", "true_label": "glass", "predicted_label": "glass", "confidence": 0.88, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "gl_2.jpg", "true_label": "glass", "predicted_label": "glass", "confidence": 0.85, "inference_time_ms": 10.0, "correct": True},
        # metal: 1 correct, 1 wrong (trash) -> MUST stay an error in 5-class eval
        {"image_path": "mt_1.jpg", "true_label": "metal", "predicted_label": "metal", "confidence": 0.95, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "mt_2.jpg", "true_label": "metal", "predicted_label": "trash", "confidence": 0.72, "inference_time_ms": 10.0, "correct": False},
        # paper: 1 correct, 1 wrong (cardboard)
        {"image_path": "pp_1.jpg", "true_label": "paper", "predicted_label": "paper", "confidence": 0.77, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "pp_2.jpg", "true_label": "paper", "predicted_label": "cardboard", "confidence": 0.65, "inference_time_ms": 10.0, "correct": False},
        # plastic: 1 correct, 1 wrong (glass)
        {"image_path": "pl_1.jpg", "true_label": "plastic", "predicted_label": "plastic", "confidence": 0.92, "inference_time_ms": 10.0, "correct": True},
        {"image_path": "pl_2.jpg", "true_label": "plastic", "predicted_label": "glass", "confidence": 0.62, "inference_time_ms": 10.0, "correct": False},
        # trash (Miscellaneous Trash): 0 correct, 2 wrong
        {"image_path": "tr_1.jpg", "true_label": "trash", "predicted_label": "paper", "confidence": 0.91, "inference_time_ms": 10.0, "correct": False},
        {"image_path": "tr_2.jpg", "true_label": "trash", "predicted_label": "metal", "confidence": 0.55, "inference_time_ms": 10.0, "correct": False},
    ]


def test_exclusion_of_trash_and_preservation_of_trash_predictions_as_errors():
    """Verify `true_label=='trash'` is excluded while `predicted_label=='trash'` stays False."""
    rows = _build_synthetic_predictions()
    five_rows, misc_rows = split_five_class_and_misc_rows(rows)

    assert len(five_rows) == 10
    assert len(misc_rows) == 2
    assert {r["true_label"] for r in five_rows} == set(FIVE_MATERIAL_CLASSES)
    assert all(r["true_label"] == "trash" for r in misc_rows)

    # Check mt_2 (true='metal', pred='trash') is retained and marked incorrect
    mt_2 = next(r for r in five_rows if r["image_path"] == "mt_2.jpg")
    assert mt_2["predicted_label"] == "trash"
    assert mt_2["correct"] is False


def test_five_class_metrics_and_miscellaneous_diagnostic():
    """Verify 5-class metrics math and separate Miscellaneous Trash diagnostic summary."""
    rows = _build_synthetic_predictions()
    five_rows, misc_rows = split_five_class_and_misc_rows(rows)
    metrics = compute_metrics_for_labels(five_rows, evaluation_labels=FIVE_MATERIAL_CLASSES)

    # 6 correct out of 10 material samples (mt_2 predicted trash -> counted wrong)
    assert metrics["num_samples"] == 10
    assert metrics["num_correct"] == 6
    assert math.isclose(metrics["accuracy"], 0.60, rel_tol=1e-6)
    # Metal recall must be 0.5 (1/2) because mt_2 predicted 'trash'
    assert math.isclose(metrics["per_class"]["metal"]["recall"], 0.5, rel_tol=1e-6)
    assert math.isclose(metrics["per_class"]["metal"]["precision"], 1.0, rel_tol=1e-6)
    # 5x6 matrix includes the 1 trash prediction in column 5 (metal row, trash col)
    assert metrics["confusion_matrix"].shape == (5, 5)
    assert metrics["confusion_matrix_with_trash_col"].shape == (5, 6)
    assert int(metrics["confusion_matrix_with_trash_col"][2, 5]) == 1

    diag = analyze_miscellaneous_trash_diagnostic(misc_rows)
    assert diag["total_images"] == 2
    assert diag["predicted_label_distribution"] == {"metal": 1, "paper": 1}
    assert math.isclose(diag["mean_confidence"], 0.73, rel_tol=1e-6)
    assert math.isclose(diag["pct_conf_ge_0_60"], 50.0, rel_tol=1e-6)
    assert math.isclose(diag["pct_conf_ge_0_90"], 50.0, rel_tol=1e-6)


def test_end_to_end_corrected_baseline_preserves_original_csvs(tmp_path):
    """Verify all generated Step 3 artifacts and confirm original CSVs are untouched."""
    results_dir = tmp_path / "results"
    predictions_csv = results_dir / "predictions.csv"
    ood_csv = results_dir / "ood_predictions.csv"

    _write_csv(predictions_csv, PREDICTIONS_CSV_COLUMNS, _build_synthetic_predictions())
    _write_csv(
        ood_csv,
        ["image_path", "ood_category", "predicted_label", "confidence", "inference_time_ms", "confident_prediction"],
        [{"image_path": "food_1.jpg", "ood_category": "Food Organics", "predicted_label": "paper", "confidence": 0.85, "inference_time_ms": 10.0, "confident_prediction": True}],
    )
    orig_pred_bytes = predictions_csv.read_bytes()
    orig_ood_bytes = ood_csv.read_bytes()

    result = run_corrected_baseline(results_dir=results_dir)

    assert predictions_csv.read_bytes() == orig_pred_bytes
    assert ood_csv.read_bytes() == orig_ood_bytes

    for path in result["artifacts"].values():
        assert path.exists() and path.stat().st_size > 0

    with result["artifacts"]["five_class_predictions_csv"].open("r", encoding="utf-8") as handle:
        five_rows = list(csv.DictReader(handle))
    assert len(five_rows) == 10
    assert list(five_rows[0].keys()) == PREDICTIONS_CSV_COLUMNS

    with result["artifacts"]["five_class_metrics_csv"].open("r", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    assert list(metric_rows[0].keys()) == FIVE_CLASS_METRICS_COLUMNS
    assert len(metric_rows) == 7  # 5 classes + macro_avg + weighted_avg

    with result["artifacts"]["baseline_comparison_csv"].open("r", encoding="utf-8") as handle:
        comp_rows = list(csv.DictReader(handle))
    assert list(comp_rows[0].keys()) == BASELINE_COMPARISON_COLUMNS
    assert len(comp_rows) == 2
    assert comp_rows[0]["baseline_role"] == "Historical baseline"
    assert comp_rows[1]["baseline_role"] == "Primary material-class baseline"

    with result["artifacts"]["miscellaneous_trash_diagnostic_csv"].open("r", encoding="utf-8") as handle:
        diag_rows = list(csv.DictReader(handle))
    assert list(diag_rows[0].keys()) == MISC_DIAGNOSTIC_COLUMNS
    assert len(diag_rows) == 1
