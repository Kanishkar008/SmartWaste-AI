"""Unit and integrity tests for Phase 5, Step 3 Textile Trash OOD investigation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.analyze_textile_ood import (
    FEATURE_ANALYSIS_COLUMNS,
    PREDICTION_ANALYSIS_COLUMNS,
    load_strict_ood_calibration_manifest,
    run_textile_investigation,
)
from evaluation.calibrate_ood_thresholds import (
    DEFAULT_LOCKED_JSON,
    DEFAULT_OOD_CAL_MANIFEST,
    DEFAULT_OOD_EVAL_MANIFEST,
)
from evaluation.evaluate_ood_rejection import compute_file_sha256
from evaluation.ood_feasibility_audit import DEFAULT_CHECKPOINT_PATH
from training.classifier_head import FIVE_CLASS_ID2LABEL, FiveClassWasteHead


def _make_dummy_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path)


def _create_synthetic_env(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(42)
    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic ID train/val caches (5 classes, clearly separated centers + small noise)
    train_feats, train_labels, train_paths = [], [], []
    val_feats, val_labels, val_paths = [], [], []
    for cls_id in range(5):
        center = np.zeros(768, dtype=np.float32)
        center[cls_id * 10] = 6.0
        for j in range(10):
            vec = center + rng.normal(0, 0.25, size=768).astype(np.float32)
            train_feats.append(vec)
            train_labels.append(cls_id)
            train_paths.append(f"train_{cls_id}_{j}.jpg")
        for j in range(6):
            vec = center + rng.normal(0, 0.25, size=768).astype(np.float32)
            val_feats.append(vec)
            val_labels.append(cls_id)
            val_paths.append(f"val_{cls_id}_{j}.jpg")

    id2label = dict(FIVE_CLASS_ID2LABEL)
    label_names = [id2label[i] for i in range(5)]
    torch.save(
        {
            "features": torch.tensor(np.stack(train_feats)),
            "labels": torch.tensor(train_labels, dtype=torch.long),
            "image_paths": train_paths,
            "absolute_paths": train_paths,
            "label_names": label_names,
            "id2label": id2label,
            "split": "train",
        },
        cache_dir / "train_features.pt",
    )
    torch.save(
        {
            "features": torch.tensor(np.stack(val_feats)),
            "labels": torch.tensor(val_labels, dtype=torch.long),
            "image_paths": val_paths,
            "absolute_paths": val_paths,
            "label_names": label_names,
            "id2label": id2label,
            "split": "validation",
        },
        cache_dir / "validation_features.pt",
    )

    head = FiveClassWasteHead(seed=42)
    with torch.no_grad():
        head.network[2].weight.zero_()
        head.network[2].bias.zero_()
        head.network[5].weight.zero_()
        head.network[5].bias.zero_()
        for cls_id in range(5):
            head.network[2].weight[cls_id, cls_id * 10] = 2.0
            head.network[5].weight[cls_id, cls_id] = 2.0

    ckpt_path = tmp_path / "best_five_class_head.pt"
    torch.save(
        {
            "head_config": {"input_dim": 768, "hidden_dim": 128, "num_classes": 5, "dropout": 0.25},
            "head_state_dict": head.state_dict(),
            "best_epoch": 29,
        },
        ckpt_path,
    )
    ckpt_sha = compute_file_sha256(ckpt_path)

    # Synthetic OOD calibration images + matching feature cache
    cal_rows = []
    ood_feats = []
    ood_specs = [
        ("Textile Trash", (180, 180, 180), 0.1, 12),   # close to class 0 -> overlapping!
        ("Food Organics", (160, 100, 40), 2.5, 10),
        ("Vegetation", (30, 150, 40), 4.0, 10),
    ]
    for cat, color, offset, count in ood_specs:
        for i in range(count):
            rel = f"{cat}/{cat}_{i}.jpg"
            _make_dummy_image(dataset_dir / rel, color)
            cal_rows.append({"image_path": rel, "true_ood_category": cat, "ood_partition": "ood_calibration"})
            vec = np.zeros(768, dtype=np.float32)
            vec[0] = 6.0 if cat == "Textile Trash" else 0.0
            vec[200] = offset + float(rng.normal(0, 0.2))
            ood_feats.append(vec + rng.normal(0, 0.2, size=768).astype(np.float32))

    cal_manifest = tmp_path / "ood_calibration_manifest.csv"
    with cal_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        writer.writeheader()
        writer.writerows(cal_rows)

    eval_manifest = tmp_path / "ood_evaluation_manifest.csv"
    with eval_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        writer.writeheader()
        writer.writerow(
            {"image_path": "Textile Trash/untouched_eval.jpg", "true_ood_category": "Textile Trash", "ood_partition": "ood_evaluation_untouched"}
        )

    ood_feat_cache = tmp_path / "ood_cal_features.pt"
    torch.save(
        {
            "features": torch.tensor(np.stack(ood_feats)),
            "image_paths": [r["image_path"] for r in cal_rows],
            "categories": [r["true_ood_category"] for r in cal_rows],
        },
        ood_feat_cache,
    )

    locked_json = tmp_path / "locked_thresholds.json"
    locked_json.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "random_state": 42,
                "target_id_retention": 0.95,
                "cov_regularization": 0.0001,
                "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "best_epoch": 29},
                "methods": {
                    "mahalanobis_only": {"method_key": "mahalanobis_only", "display_name": "Mahal", "score_type": "single", "threshold": 20.0},
                    "mahalanobis_plus_entropy": {
                        "method_key": "mahalanobis_plus_entropy",
                        "display_name": "M+Ent",
                        "score_type": "z_standardized_linear_combination",
                        "secondary_feature": "entropy",
                        "standardization": {"mahalanobis_id_mean": 15.0, "mahalanobis_id_std": 3.0, "secondary_id_mean": 0.5, "secondary_id_std": 0.2},
                        "w_mahalanobis": 0.65,
                        "w_secondary": 0.35,
                        "threshold": 1.3,
                    },
                    "mahalanobis_plus_energy": {
                        "method_key": "mahalanobis_plus_energy",
                        "display_name": "M+E",
                        "score_type": "z_standardized_linear_combination",
                        "secondary_feature": "energy",
                        "standardization": {"mahalanobis_id_mean": 15.0, "mahalanobis_id_std": 3.0, "secondary_id_mean": -5.0, "secondary_id_std": 1.0},
                        "w_mahalanobis": 0.5,
                        "w_secondary": 0.5,
                        "threshold": 1.1,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    return {
        "dataset_dir": dataset_dir,
        "cache_dir": cache_dir,
        "ckpt_path": ckpt_path,
        "locked_json": locked_json,
        "cal_manifest": cal_manifest,
        "eval_manifest": eval_manifest,
        "ood_feat_cache": ood_feat_cache,
        "out_dir": tmp_path / "out",
    }


def test_strict_manifest_guards_reject_eval_overlap_and_bad_partition(tmp_path: Path) -> None:
    env = _create_synthetic_env(tmp_path)
    # Valid calibration load passes
    items = load_strict_ood_calibration_manifest(
        ood_cal_manifest=env["cal_manifest"],
        ood_eval_manifest=env["eval_manifest"],
        test_csv=None,
        dataset_dir=env["dataset_dir"],
    )
    assert len(items) == 32

    # Leakage guard 1: Overlapping path with eval manifest raises
    with env["eval_manifest"].open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        writer.writerow(
            {"image_path": "Textile Trash/Textile Trash_0.jpg", "true_ood_category": "Textile Trash", "ood_partition": "ood_evaluation_untouched"}
        )
    with pytest.raises(ValueError, match="Data leakage guard"):
        load_strict_ood_calibration_manifest(
            ood_cal_manifest=env["cal_manifest"],
            ood_eval_manifest=env["eval_manifest"],
            test_csv=None,
            dataset_dir=env["dataset_dir"],
        )

    # Leakage guard 2: Non-calibration partition row raises
    bad_cal = tmp_path / "bad_cal.csv"
    bad_cal.write_text(
        "image_path,true_ood_category,ood_partition\n"
        "Textile Trash/Textile Trash_0.jpg,Textile Trash,ood_evaluation_untouched\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ood_partition='ood_calibration'"):
        load_strict_ood_calibration_manifest(
            ood_cal_manifest=bad_cal,
            ood_eval_manifest=None,
            test_csv=None,
            dataset_dir=env["dataset_dir"],
        )


def test_end_to_end_synthetic_investigation_outputs_and_invariance(tmp_path: Path) -> None:
    env = _create_synthetic_env(tmp_path)
    ckpt_sha_before = compute_file_sha256(env["ckpt_path"])
    locked_sha_before = compute_file_sha256(env["locked_json"])

    res = run_textile_investigation(
        checkpoint_path=env["ckpt_path"],
        locked_json_path=env["locked_json"],
        cache_dir=env["cache_dir"],
        ood_cal_manifest=env["cal_manifest"],
        ood_eval_manifest=env["eval_manifest"],
        test_csv=None,
        dataset_dir=env["dataset_dir"],
        output_dir=env["out_dir"],
        feature_cache_path=env["ood_feat_cache"],
        visual_notes="Synthetic test visual notes.",
        show_progress=False,
    )

    assert compute_file_sha256(env["ckpt_path"]) == ckpt_sha_before
    assert compute_file_sha256(env["locked_json"]) == locked_sha_before

    pred_csv = res["artifacts"]["textile_prediction_analysis_csv"]
    feat_csv = res["artifacts"]["textile_feature_analysis_csv"]
    gallery_png = res["artifacts"]["textile_error_gallery_png"]
    report_txt = res["artifacts"]["textile_investigation_report_txt"]
    assert pred_csv.exists() and feat_csv.exists() and gallery_png.exists() and report_txt.exists()

    with pred_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PREDICTION_ANALYSIS_COLUMNS
        rows = list(reader)
    assert len(rows) == 12
    for row in rows:
        m_vals = [float(row[f"mahal_dist_{c}"]) for c in FIVE_CLASS_ID2LABEL.values()]
        assert np.isclose(min(m_vals), float(row["min_mahalanobis_distance"]), atol=1e-4)

    with feat_csv.open("r", encoding="utf-8", newline="") as handle:
        freader = csv.DictReader(handle)
        assert freader.fieldnames == FEATURE_ANALYSIS_COLUMNS
        frows = list(freader)
    groups = {r["group_name"] for r in frows}
    assert {"Validation_ID_All", "OOD_Textile_Trash_All", "OOD_Food_Organics", "OOD_Vegetation"}.issubset(groups)

    report = report_txt.read_text(encoding="utf-8")
    for marker in ("Q1.", "Q2.", "Q3.", "Q4.", "Q5.", "Option A:", "Option B:", "Option C:", "Option D:"):
        assert marker in report


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "realwaste" / "realwaste-main" / "RealWaste").exists()
    or not DEFAULT_CHECKPOINT_PATH.exists(),
    reason="Local RealWaste dataset and trained checkpoint are excluded from public source-only release.",
)
def test_real_workspace_calibration_manifest_strict_disjointness() -> None:
    cal_items = load_strict_ood_calibration_manifest(
        ood_cal_manifest=DEFAULT_OOD_CAL_MANIFEST,
        ood_eval_manifest=DEFAULT_OOD_EVAL_MANIFEST,
    )
    assert len(cal_items) == 582
    textile_items = [x for x in cal_items if x["true_ood_category"] == "Textile Trash"]
    assert len(textile_items) == 159
    assert DEFAULT_CHECKPOINT_PATH.exists() and DEFAULT_LOCKED_JSON.exists()
