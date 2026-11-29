"""Unit tests for Phase 5, Step 2 OOD threshold calibration and locked final evaluation."""

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from evaluation.calibrate_ood_thresholds import (
    calibrate_single_score_method,
    load_ood_calibration_scores,
    run_threshold_calibration,
)
from evaluation.corrected_baseline import PREDICTIONS_CSV_COLUMNS
from evaluation.evaluate_ood_rejection import (
    FINAL_METRICS_CSV_COLUMNS,
    load_locked_thresholds_config,
    run_final_ood_evaluation,
)
from training.classifier_head import FIVE_CLASS_ID2LABEL, FiveClassWasteHead


class _DummyVisionModel(nn.Module):
    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        # ID images have pixel value ~0.1 -> feature block 0; OOD images have pixel value ~0.9 -> block 700
        brightness = pixel_values[:, 0, 0, 0]
        feats = torch.zeros((b, 196, 768), dtype=torch.float32)
        for i in range(b):
            if brightness[i] > 0.5:
                feats[i, :, 700:768] = 3.0
            else:
                feats[i, :, 0:32] = 3.0
        return SimpleNamespace(last_hidden_state=feats, pooler_output=torch.zeros(b, 768))


class _DummyFullModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _DummyVisionModel()
        self.classifier = nn.Linear(768, 6)


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        tensors = []
        for im in images:
            r, _, _ = im.getpixel((0, 0))
            tensors.append(torch.full((3, 16, 16), r / 255.0, dtype=torch.float32))
        return {"pixel_values": torch.stack(tensors, dim=0)}


def _make_cache(path: Path, split: str, per_class: int) -> None:
    feats_list, labels_list, rels, abss = [], [], [], []
    for cid in range(5):
        base = torch.zeros(768)
        base[cid * 32 : (cid + 1) * 32] = 3.0
        for i in range(per_class):
            feats_list.append(base.unsqueeze(0) + 0.02 * i)
            labels_list.append(cid)
            p = path.parent / split / f"{cid}_{i}.jpg"
            rels.append(str(p))
            abss.append(str(p.resolve()).lower())

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(feats_list, dim=0),
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "image_paths": rels,
            "absolute_paths": abss,
            "id2label": dict(FIVE_CLASS_ID2LABEL),
            "feature_dim": 768,
            "split": split,
        },
        path,
    )


def test_score_direction_and_data_separation_guards():
    """Verify larger Mahalanobis score indicates OOD and inverted scores are rejected."""
    id_scores = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    ood_scores = np.array([30.0, 35.0, 40.0, 45.0, 50.0])

    cal = calibrate_single_score_method("mahalanobis_only", "Mahal", id_scores, ood_scores, 0.95)
    assert "higher_means_more_ood" in cal["direction"]
    assert cal["threshold"] > 16.0
    assert math.isclose(cal["calibration_metrics"]["ood_rejection_rate"], 1.0, abs_tol=1e-6)

    # Inverted direction (OOD <= ID) must raise ValueError
    with pytest.raises(ValueError, match="Score direction check failed"):
        calibrate_single_score_method("mahalanobis_only", "Bad", ood_scores, id_scores, 0.95)


def test_calibration_rejects_overlapping_ood_splits(tmp_path):
    """Verify calibration stops if ood_calibration and ood_evaluation overlap."""
    cal_m = tmp_path / "ood_cal.csv"
    eval_m = tmp_path / "ood_eval.csv"
    preds_csv = tmp_path / "ood_preds.csv"

    with cal_m.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        w.writeheader()
        w.writerow({"image_path": "dup.jpg", "true_ood_category": "Vegetation", "ood_partition": "ood_calibration"})
    with eval_m.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        w.writeheader()
        w.writerow({"image_path": "dup.jpg", "true_ood_category": "Vegetation", "ood_partition": "ood_evaluation_untouched"})
    preds_csv.write_text("image_path,true_ood_category,predicted_material,maximum_softmax_confidence,entropy,energy_score,min_cosine_distance,min_mahalanobis_distance,inference_time_ms\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Data separation failure"):
        load_ood_calibration_scores(cal_m, eval_m, preds_csv)


def test_threshold_locking_reproducibility_and_final_evaluation(tmp_path):
    """Verify end-to-end calibration locking, reproducibility, and untouched final evaluation."""
    ckpt_path = tmp_path / "best_five_class_head.pt"
    head = FiveClassWasteHead(seed=42)
    torch.save(
        {
            "head_state_dict": head.state_dict(),
            "head_config": {"input_dim": 768, "hidden_dim": 128, "num_classes": 5, "dropout": 0.25},
            "id2label": dict(FIVE_CLASS_ID2LABEL),
            "label2id": {v: k for k, v in FIVE_CLASS_ID2LABEL.items()},
            "best_epoch": 29,
            "best_val_macro_f1": 0.8425,
        },
        ckpt_path,
    )
    orig_ckpt_bytes = ckpt_path.read_bytes()

    cache_dir = tmp_path / "cache"
    _make_cache(cache_dir / "train_features.pt", "train", per_class=4)
    _make_cache(cache_dir / "validation_features.pt", "validation", per_class=4)

    dataset_dir = tmp_path / "realwaste"
    out_dir = tmp_path / "ood_detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create synthetic OOD images (bright R=230 -> shifted feature vector)
    ood_preds_rows = []
    cal_rows, eval_rows = [], []
    for cat in ("Food Organics", "Textile Trash", "Vegetation"):
        for i in range(4):
            rel = f"RealWaste/{cat}/{cat}_{i}.jpg"
            p = dataset_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(230, 230, 230)).save(p, format="JPEG")
            ood_preds_rows.append(
                {
                    "image_path": rel,
                    "true_ood_category": cat,
                    "predicted_material": "paper",
                    "maximum_softmax_confidence": "0.45",
                    "entropy": "1.30",
                    "energy_score": "-1.20",
                    "min_cosine_distance": "0.50",
                    "min_mahalanobis_distance": "65.0",
                    "inference_time_ms": "10.0",
                }
            )
            if i < 2:
                cal_rows.append({"image_path": rel, "true_ood_category": cat, "ood_partition": "ood_calibration"})
            else:
                eval_rows.append({"image_path": rel, "true_ood_category": cat, "ood_partition": "ood_evaluation_untouched"})

    with (out_dir / "new_head_ood_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ood_preds_rows[0].keys()))
        w.writeheader()
        w.writerows(ood_preds_rows)
    with (out_dir / "ood_calibration_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        w.writeheader()
        w.writerows(cal_rows)
    with (out_dir / "ood_evaluation_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_ood_category", "ood_partition"])
        w.writeheader()
        w.writerows(eval_rows)

    # Reproducible calibration locking (run twice -> identical locked_thresholds.json)
    cal1 = run_threshold_calibration(
        checkpoint_path=ckpt_path,
        cache_dir=cache_dir,
        ood_cal_manifest=out_dir / "ood_calibration_manifest.csv",
        ood_eval_manifest=out_dir / "ood_evaluation_manifest.csv",
        ood_preds_csv=out_dir / "new_head_ood_predictions.csv",
        output_dir=out_dir,
        expected_best_epoch=29,
    )
    locked_bytes_1 = cal1["locked_thresholds_json"].read_bytes()

    cal2 = run_threshold_calibration(
        checkpoint_path=ckpt_path,
        cache_dir=cache_dir,
        ood_cal_manifest=out_dir / "ood_calibration_manifest.csv",
        ood_eval_manifest=out_dir / "ood_evaluation_manifest.csv",
        ood_preds_csv=out_dir / "new_head_ood_predictions.csv",
        output_dir=out_dir,
        expected_best_epoch=29,
    )
    assert cal2["locked_thresholds_json"].read_bytes() == locked_bytes_1

    # Create held-out ID test images (dark R=20 -> ID feature vector)
    id_csv = tmp_path / "five_class_predictions.csv"
    id_rows = []
    for cls in ("cardboard", "glass", "metal", "paper", "plastic"):
        for i in range(2):
            rel = f"RealWaste/{cls.capitalize()}/{cls}_{i}.jpg"
            p = dataset_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(20, 20, 20)).save(p, format="JPEG")
            id_rows.append(
                {
                    "image_path": rel,
                    "true_label": cls,
                    "predicted_label": cls,
                    "confidence": "0.90",
                    "inference_time_ms": "10.0",
                    "correct": "True",
                }
            )
    with id_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PREDICTIONS_CSV_COLUMNS)
        w.writeheader()
        w.writerows(id_rows)

    # Final evaluation must NOT modify locked_thresholds.json or checkpoint
    with patch("evaluation.evaluate_ood_rejection.load_model", return_value=(_DummyFullModel(), _DummyProcessor(), torch.device("cpu"))):
        eval_res = run_final_ood_evaluation(
            locked_json_path=cal1["locked_thresholds_json"],
            checkpoint_path=ckpt_path,
            cache_dir=cache_dir,
            id_test_csv=id_csv,
            final_test_preds_csv=None,
            ood_eval_manifest=out_dir / "ood_evaluation_manifest.csv",
            ood_cal_manifest=out_dir / "ood_calibration_manifest.csv",
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            train_manifest=None,
            val_manifest=None,
            batch_size=2,
            num_threads=2,
            expected_id_total=10,
            expected_id_per_class=2,
            expected_ood_total=6,
            expected_best_epoch=29,
            show_progress=False,
        )

    assert cal1["locked_thresholds_json"].read_bytes() == locked_bytes_1
    assert ckpt_path.read_bytes() == orig_ckpt_bytes
    for artifact in eval_res["artifacts"].values():
        assert artifact.exists() and artifact.stat().st_size > 0

    with eval_res["artifacts"]["final_ood_rejection_metrics_csv"].open("r", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))
    assert list(m_rows[0].keys()) == FINAL_METRICS_CSV_COLUMNS
    # 3 methods * (1 combined + 3 OOD categories) = 12 rows
    assert len(m_rows) == 12
    assert load_locked_thresholds_config(cal1["locked_thresholds_json"])["checkpoint"]["sha256"]
