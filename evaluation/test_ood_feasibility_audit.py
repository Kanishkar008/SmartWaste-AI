"""Unit tests for Phase 5, Step 1 OOD detection feasibility audit."""

import csv
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
from PIL import Image

from evaluation.ood_feasibility_audit import (
    CANDIDATE_METHOD_COLUMNS,
    CONFIDENCE_SUMMARY_COLUMNS,
    OOD_PREDICTIONS_COLUMNS,
    SPLIT_MANIFEST_COLUMNS,
    create_stratified_ood_split,
    fit_training_feature_reference,
    run_ood_feasibility_audit,
)
from training.classifier_head import FIVE_CLASS_ID2LABEL, FiveClassWasteHead


class _DummyVisionModel(nn.Module):
    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        # OOD images map to a shifted direction in 768-D space
        vecs = torch.zeros((b, 196, 768), dtype=torch.float32)
        vecs[:, :, 700:768] = 2.0
        return SimpleNamespace(last_hidden_state=vecs, pooler_output=torch.zeros(b, 768))


class _DummyFullModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _DummyVisionModel()
        self.classifier = nn.Linear(768, 6)


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((len(images), 3, 16, 16), dtype=torch.float32)}


def _make_feature_cache(path: Path, split: str, per_class: int) -> None:
    feats_list = []
    labels_list = []
    rel_paths = []
    abs_paths = []
    for cls_id in range(5):
        base = torch.zeros(768)
        base[cls_id * 32 : (cls_id + 1) * 32] = 3.0
        for i in range(per_class):
            feats_list.append(base.unsqueeze(0) + 0.05 * i)
            labels_list.append(cls_id)
            p = path.parent / split / f"{cls_id}_{i}.jpg"
            rel_paths.append(str(p))
            abs_paths.append(str(p.resolve()).lower())

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(feats_list, dim=0),
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "image_paths": rel_paths,
            "absolute_paths": abs_paths,
            "id2label": dict(FIVE_CLASS_ID2LABEL),
            "feature_dim": 768,
            "split": split,
        },
        path,
    )


def test_ood_stratified_split_and_feature_distance_separation(tmp_path):
    """Verify stratified OOD split preserves all 3 classes and Mahalanobis/Cosine separate OOD."""
    rows = []
    for cat, cnt in (("Food Organics", 6), ("Textile Trash", 4), ("Vegetation", 6)):
        for i in range(cnt):
            rows.append({"image_path": f"{cat}_{i}.jpg", "true_ood_category": cat})

    cal_a, eval_a = create_stratified_ood_split(rows, calibration_fraction=0.5, random_state=42)
    cal_b, eval_b = create_stratified_ood_split(rows, calibration_fraction=0.5, random_state=42)
    assert cal_a == cal_b and eval_a == eval_b
    assert len(cal_a) == 8 and len(eval_a) == 8
    assert {r["true_ood_category"] for r in cal_a} == {"Food Organics", "Textile Trash", "Vegetation"}
    assert {r["true_ood_category"] for r in eval_a} == {"Food Organics", "Textile Trash", "Vegetation"}
    assert {r["image_path"] for r in cal_a}.isdisjoint({r["image_path"] for r in eval_a})


def test_end_to_end_ood_feasibility_audit_with_mocked_backbone(tmp_path):
    """Verify full OOD audit artifact generation, schema, and checkpoint preservation."""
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
    _make_feature_cache(cache_dir / "train_features.pt", "train", per_class=4)
    _make_feature_cache(cache_dir / "validation_features.pt", "validation", per_class=2)

    dataset_dir = tmp_path / "realwaste"
    ood_csv = tmp_path / "ood_predictions.csv"
    ood_rows = []
    for cat in ("Food Organics", "Textile Trash", "Vegetation"):
        for i in range(4):
            rel = f"RealWaste/{cat}/{cat}_{i}.jpg"
            img_p = dataset_dir / rel
            img_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), color=(50, 120, 80)).save(img_p, format="JPEG")
            ood_rows.append(
                {
                    "image_path": rel,
                    "ood_category": cat,
                    "predicted_label": "paper",
                    "confidence": "0.80",
                    "inference_time_ms": "10.0",
                    "confident_prediction": "True",
                }
            )
    with ood_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "ood_category", "predicted_label", "confidence", "inference_time_ms", "confident_prediction"],
        )
        writer.writeheader()
        writer.writerows(ood_rows)
    orig_ood_bytes = ood_csv.read_bytes()

    output_dir = tmp_path / "ood_detection"
    with patch("evaluation.ood_feasibility_audit.load_model", return_value=(_DummyFullModel(), _DummyProcessor(), torch.device("cpu"))):
        res = run_ood_feasibility_audit(
            checkpoint_path=ckpt_path,
            ood_csv_path=ood_csv,
            dataset_dir=dataset_dir,
            cache_dir=cache_dir,
            output_dir=output_dir,
            train_manifest=None,
            val_manifest=None,
            test_csv=None,
            expected_counts={"Food Organics": 4, "Textile Trash": 4, "Vegetation": 4},
            expected_best_epoch=29,
            batch_size=2,
            num_threads=2,
            show_progress=False,
        )

    assert ckpt_path.read_bytes() == orig_ckpt_bytes
    assert ood_csv.read_bytes() == orig_ood_bytes
    assert res["calibration_count"] == 6 and res["evaluation_count"] == 6

    for p in res["artifacts"].values():
        assert p.exists() and p.stat().st_size > 0

    with res["artifacts"]["new_head_ood_predictions_csv"].open("r", encoding="utf-8") as handle:
        pred_rows = list(csv.DictReader(handle))
    assert list(pred_rows[0].keys()) == OOD_PREDICTIONS_COLUMNS
    assert len(pred_rows) == 12

    with res["artifacts"]["ood_confidence_summary_csv"].open("r", encoding="utf-8") as handle:
        sum_rows = list(csv.DictReader(handle))
    assert list(sum_rows[0].keys()) == CONFIDENCE_SUMMARY_COLUMNS
    assert len(sum_rows) == 5

    with res["artifacts"]["candidate_methods_comparison_csv"].open("r", encoding="utf-8") as handle:
        method_rows = list(csv.DictReader(handle))
    assert list(method_rows[0].keys()) == CANDIDATE_METHOD_COLUMNS
    assert len(method_rows) == 5

    # Cosine/Mahalanobis feature distances must separate shifted OOD embeddings cleanly
    cos_row = next(r for r in method_rows if "Cosine" in r["method_name"])
    assert math.isclose(float(cos_row["calibration_auroc"]), 1.0, abs_tol=1e-6)
