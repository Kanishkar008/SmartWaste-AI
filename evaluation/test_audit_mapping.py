"""Unit tests for Phase 3, Step 2 dataset label mapping audit (`evaluation/audit_mapping.py`)."""

import csv
from pathlib import Path

from PIL import Image

from evaluation.audit_mapping import (
    MISC_AUDIT_CSV_COLUMNS,
    build_manual_audit_template_rows,
    extract_miscellaneous_trash_rows,
    run_label_mapping_audit,
    select_five_category_samples,
)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _create_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="JPEG")


def test_audit_extracts_misc_trash_and_keeps_annotation_fields_blank(tmp_path):
    """Verify Miscellaneous Trash extraction and strictly blank manual columns."""
    dataset_dir = tmp_path / "realwaste"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    results_dir = tmp_path / "results"
    (dataset_dir / "README.md").write_text("# RealWaste\nSample doc.", encoding="utf-8")

    pred_rows = []
    folders = {
        "cardboard": "Cardboard",
        "glass": "Glass",
        "metal": "Metal",
        "paper": "Paper",
        "plastic": "Plastic",
        "trash": "Miscellaneous Trash",
    }

    for idx, (label, folder) in enumerate(folders.items()):
        for j in range(4):
            rel = f"{folder}/{folder.replace(' ', '_')}_{j}.jpg"
            _create_image(dataset_dir / rel, color=(40 * idx % 255, 50 * j % 255, 100))
            pred_rows.append(
                {
                    "image_path": rel,
                    "true_label": label,
                    "predicted_label": "paper",
                    "confidence": "0.80",
                    "inference_time_ms": "12.0",
                    "correct": str(label == "paper"),
                }
            )

    predictions_csv = results_dir / "predictions.csv"
    _write_csv(
        predictions_csv,
        ["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        pred_rows,
    )
    original_csv_bytes = predictions_csv.read_bytes()

    misc_rows = extract_miscellaneous_trash_rows(pred_rows)
    assert len(misc_rows) == 4
    template_rows = build_manual_audit_template_rows(misc_rows)
    for row in template_rows:
        assert row["original_dataset_label"] == "Miscellaneous Trash"
        assert row["manually_identified_material"] == ""
        assert row["mapping_confidence"] == ""
        assert row["notes"] == ""

    # Deterministic 5-category sampling check
    sample_a = select_five_category_samples(pred_rows, samples_per_class=2, random_state=42)
    sample_b = select_five_category_samples(pred_rows, samples_per_class=2, random_state=42)
    assert sample_a == sample_b
    assert set(sample_a.keys()) == {"cardboard", "glass", "metal", "paper", "plastic"}

    outputs = run_label_mapping_audit(
        results_dir=results_dir,
        dataset_dir=dataset_dir,
        five_class_samples=2,
        random_state=42,
    )

    # predictions.csv must remain completely untouched
    assert predictions_csv.read_bytes() == original_csv_bytes

    for path in outputs.values():
        assert path.exists() and path.stat().st_size > 0

    with outputs["miscellaneous_trash_manual_audit_csv"].open("r", encoding="utf-8") as handle:
        audit_rows = list(csv.DictReader(handle))
    assert list(audit_rows[0].keys()) == MISC_AUDIT_CSV_COLUMNS
    assert len(audit_rows) == 4
    assert all(r["manually_identified_material"] == "" for r in audit_rows)
    assert all(r["mapping_confidence"] == "" for r in audit_rows)
    assert all(r["notes"] == "" for r in audit_rows)
