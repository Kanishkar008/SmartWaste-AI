"""Unit tests for Phase 4, Step 1 training dataset readiness audit."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.readiness_audit import (
    DUPLICATE_AUDIT_COLUMNS,
    FIVE_MATERIAL_FOLDERS,
    INVENTORY_COLUMNS,
    MANIFEST_COLUMNS,
    SPLIT_SUMMARY_COLUMNS,
    EXCLUDED_FOLDERS,
    run_readiness_audit,
)


def _save_patterned_jpeg(path: Path, seed: int) -> None:
    """Create a distinct textured RGB JPEG so distinct images do not collide on dHash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


def _build_synthetic_dataset_and_test_csv(tmp_path: Path) -> tuple[Path, Path, Path, bytes]:
    dataset_dir = tmp_path / "realwaste"
    results_dir = tmp_path / "results"
    base = dataset_dir / "RealWaste"

    test_rows = []
    seed = 1
    for folder, label in FIVE_MATERIAL_FOLDERS.items():
        for i in range(12):
            img_path = base / folder / f"{folder}_{i}.jpg"
            _save_patterned_jpeg(img_path, seed=seed)
            seed += 1
            if i < 2:
                # First 2 images per class are held-out test images (10 total)
                test_rows.append(
                    {
                        "image_path": f"RealWaste/{folder}/{folder}_{i}.jpg",
                        "true_label": label,
                        "predicted_label": label,
                        "confidence": "0.90",
                        "inference_time_ms": "10.0",
                        "correct": "True",
                    }
                )

    # Create an exact duplicate INSIDE Cardboard candidate pool (Cardboard_2 == Cardboard_dup)
    dup_src = base / "Cardboard" / "Cardboard_2.jpg"
    dup_dst = base / "Cardboard" / "Cardboard_dup.jpg"
    dup_dst.write_bytes(dup_src.read_bytes())

    # Create an exact duplicate of a TEST image inside Metal candidate pool (leakage risk!)
    test_metal_src = base / "Metal" / "Metal_0.jpg"
    leak_cand_dst = base / "Metal" / "Metal_test_clone.jpg"
    leak_cand_dst.write_bytes(test_metal_src.read_bytes())

    # Create excluded folders with 2 images each
    for exc_folder in EXCLUDED_FOLDERS:
        for i in range(2):
            _save_patterned_jpeg(base / exc_folder / f"{exc_folder}_{i}.jpg", seed=seed)
            seed += 1

    test_csv = results_dir / "five_class_predictions.csv"
    test_csv.parent.mkdir(parents=True, exist_ok=True)
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerows(test_rows)

    return dataset_dir, results_dir, test_csv, test_csv.read_bytes()


def test_readiness_audit_prevents_leakage_and_keeps_duplicate_groups_together(tmp_path):
    """Verify zero test leakage, group integrity, reproducibility, and file preservation."""
    dataset_dir, results_dir, test_csv, orig_test_bytes = _build_synthetic_dataset_and_test_csv(tmp_path)

    res1 = run_readiness_audit(
        dataset_dir=dataset_dir,
        results_dir=results_dir,
        test_csv_path=test_csv,
        random_state=42,
    )

    # Original test CSV must be completely unchanged
    assert test_csv.read_bytes() == orig_test_bytes

    for path in res1["artifacts"].values():
        assert path.exists() and path.stat().st_size > 0

    with res1["artifacts"]["train_manifest_csv"].open("r", encoding="utf-8") as handle:
        train_rows = list(csv.DictReader(handle))
    with res1["artifacts"]["validation_manifest_csv"].open("r", encoding="utf-8") as handle:
        val_rows = list(csv.DictReader(handle))

    assert list(train_rows[0].keys()) == MANIFEST_COLUMNS
    assert list(val_rows[0].keys()) == MANIFEST_COLUMNS

    train_abs = {r["absolute_path"] for r in train_rows}
    val_abs = {r["absolute_path"] for r in val_rows}
    assert len(train_abs & val_abs) == 0

    # No held-out test images (or exact clone of Metal_0.jpg) in train or validation
    all_manifest_names = {Path(r["image_path"]).name for r in train_rows + val_rows}
    for folder in FIVE_MATERIAL_FOLDERS:
        assert f"{folder}_0.jpg" not in all_manifest_names
        assert f"{folder}_1.jpg" not in all_manifest_names
    assert "Metal_test_clone.jpg" not in all_manifest_names

    # Valid class labels only (no Miscellaneous Trash or OOD)
    valid_labels = set(FIVE_MATERIAL_FOLDERS.values())
    assert {r["label"] for r in train_rows}.issubset(valid_labels)
    assert {r["label"] for r in val_rows}.issubset(valid_labels)

    # Candidate duplicate group (Cardboard_2.jpg and Cardboard_dup.jpg) must be in the SAME split
    train_names = {Path(r["image_path"]).name for r in train_rows}
    val_names = {Path(r["image_path"]).name for r in val_rows}
    assert ("Cardboard_2.jpg" in train_names) == ("Cardboard_dup.jpg" in train_names)
    assert ("Cardboard_2.jpg" in val_names) == ("Cardboard_dup.jpg" in val_names)
    train_groups = {r["group_id"] for r in train_rows}
    val_groups = {r["group_id"] for r in val_rows}
    assert len(train_groups & val_groups) == 0

    # Check CSV schemas
    with res1["artifacts"]["dataset_inventory_csv"].open("r", encoding="utf-8") as handle:
        inv_rows = list(csv.DictReader(handle))
    assert list(inv_rows[0].keys()) == INVENTORY_COLUMNS
    assert len(inv_rows) == 9

    with res1["artifacts"]["duplicate_audit_csv"].open("r", encoding="utf-8") as handle:
        dup_rows = list(csv.DictReader(handle))
    assert list(dup_rows[0].keys()) == DUPLICATE_AUDIT_COLUMNS
    assert len(dup_rows) >= 2

    with res1["artifacts"]["dataset_split_summary_csv"].open("r", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))
    assert list(split_rows[0].keys()) == SPLIT_SUMMARY_COLUMNS
    assert len(split_rows) == 5

    # Reproducibility check
    res2 = run_readiness_audit(
        dataset_dir=dataset_dir,
        results_dir=results_dir,
        test_csv_path=test_csv,
        random_state=42,
    )
    with res2["artifacts"]["train_manifest_csv"].open("r", encoding="utf-8") as handle:
        train_rows_2 = list(csv.DictReader(handle))
    assert train_rows == train_rows_2
