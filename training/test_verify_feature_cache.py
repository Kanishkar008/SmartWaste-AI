"""Unit tests for `training/verify_feature_cache.py`."""

import csv
import json
from pathlib import Path

import pytest
import torch

from training.classifier_head import FIVE_CLASS_ID2LABEL
from training.verify_feature_cache import verify_feature_caches


def _create_mock_cache_and_manifests(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    classes = ["cardboard", "glass", "metal", "paper", "plastic"]

    def _build_split(split: str, per_class: int) -> tuple[Path, Path]:
        manifest_path = tmp_path / f"{split}_manifest.csv"
        manifest_rows = []
        feats_list = []
        labels_list = []
        rel_paths = []
        abs_paths = []
        label_names = []

        for cls_id, cls_name in enumerate(classes):
            for i in range(per_class):
                rel = f"imgs/{split}/{cls_name}_{i}.jpg"
                abs_p = str((tmp_path / rel).resolve()).lower()
                manifest_rows.append(
                    {
                        "image_path": rel,
                        "absolute_path": abs_p,
                        "label": cls_name,
                        "original_category": cls_name.capitalize(),
                        "split": split,
                        "group_id": len(manifest_rows),
                        "sha256": f"h_{split}_{cls_id}_{i}",
                    }
                )
                feats_list.append(torch.ones(1, 768) * (cls_id + 1))
                labels_list.append(cls_id)
                rel_paths.append(rel)
                abs_paths.append(abs_p)
                label_names.append(cls_name)

        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["image_path", "absolute_path", "label", "original_category", "split", "group_id", "sha256"],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        pt_path = cache_dir / f"{split}_features.pt"
        torch.save(
            {
                "features": torch.cat(feats_list, dim=0),
                "labels": torch.tensor(labels_list, dtype=torch.long),
                "image_paths": rel_paths,
                "absolute_paths": abs_paths,
                "label_names": label_names,
                "id2label": dict(FIVE_CLASS_ID2LABEL),
                "model_id": "introvoyz045/Trash-Net",
                "pooling": "mean_last_hidden_state",
                "feature_dim": 768,
                "split": split,
            },
            pt_path,
        )

        meta_path = cache_dir / f"{split}_cache_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "split": split,
                    "num_samples": len(manifest_rows),
                    "feature_dim": 768,
                    "class_counts": {c: per_class for c in classes},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_path, pt_path

    train_manifest, _ = _build_split("train", per_class=3)
    val_manifest, _ = _build_split("validation", per_class=2)

    test_csv = tmp_path / "five_class_predictions.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(tmp_path / "imgs" / "test" / "held_out_0.jpg"),
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.90",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    return cache_dir, train_manifest, val_manifest, test_csv


def test_verify_feature_caches_passes_on_valid_data(tmp_path):
    """Verify valid caches pass all checks and produce verification report."""
    cache_dir, train_manifest, val_manifest, test_csv = _create_mock_cache_and_manifests(tmp_path)

    result = verify_feature_caches(
        cache_dir=cache_dir,
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        test_csv_path=test_csv,
        expected_train_count=15,
        expected_val_count=10,
        expected_train_class_counts={c: 3 for c in FIVE_CLASS_ID2LABEL.values()},
        expected_val_class_counts={c: 2 for c in FIVE_CLASS_ID2LABEL.values()},
        check_processor=False,
        write_report=True,
    )

    assert result["all_passed"] is True
    assert result["train_shape"] == (15, 768)
    assert result["val_shape"] == (10, 768)
    assert result["report_path"].exists()


def test_verify_feature_caches_detects_nan_and_test_leakage(tmp_path):
    """Verify NaNs and held-out test leakage in caches fail verification."""
    cache_dir, train_manifest, val_manifest, test_csv = _create_mock_cache_and_manifests(tmp_path)

    # Inject NaN into train_features.pt
    train_pt = cache_dir / "train_features.pt"
    bundle = torch.load(train_pt, map_location="cpu", weights_only=True)
    bundle["features"][0, 0] = float("nan")
    torch.save(bundle, train_pt)

    with pytest.raises(AssertionError, match="6_no_nan_or_inf"):
        verify_feature_caches(
            cache_dir=cache_dir,
            train_manifest=train_manifest,
            val_manifest=val_manifest,
            test_csv_path=test_csv,
            expected_train_count=15,
            expected_val_count=10,
            expected_train_class_counts={c: 3 for c in FIVE_CLASS_ID2LABEL.values()},
            expected_val_class_counts={c: 2 for c in FIVE_CLASS_ID2LABEL.values()},
            check_processor=False,
            write_report=False,
        )

    # Restore finite values, then inject a held-out test path into test_csv matching train[0]
    bundle["features"][0, 0] = 1.0
    torch.save(bundle, train_pt)
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": bundle["absolute_paths"][0],
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.90",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    with pytest.raises(AssertionError, match="9_zero_held_out_test_paths"):
        verify_feature_caches(
            cache_dir=cache_dir,
            train_manifest=train_manifest,
            val_manifest=val_manifest,
            test_csv_path=test_csv,
            expected_train_count=15,
            expected_val_count=10,
            expected_train_class_counts={c: 3 for c in FIVE_CLASS_ID2LABEL.values()},
            expected_val_class_counts={c: 2 for c in FIVE_CLASS_ID2LABEL.values()},
            check_processor=False,
            write_report=False,
        )
