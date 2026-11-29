"""Unit tests for `training/train_head.py` using synthetic feature caches."""

import csv
import json
from pathlib import Path

import pytest
import torch

from training.classifier_head import FIVE_CLASS_ID2LABEL, FiveClassWasteHead
from training.train_head import (
    HISTORY_COLUMNS,
    compute_class_weights_if_justified,
    load_trained_head_checkpoint,
    train_classifier_head,
)


def _make_separable_cache(
    path: Path,
    split: str,
    counts_per_class: list[int],
    seed: int,
) -> None:
    """Create a synthetic 768-D cached feature bundle with learnable class signal."""
    gen = torch.Generator().manual_seed(seed)
    feats_list = []
    labels_list = []
    rel_paths = []
    abs_paths = []

    for cls_id, cnt in enumerate(counts_per_class):
        # Distinct class mean vector across different slices of the 768-D space
        base = torch.zeros(768)
        base[cls_id * 32 : (cls_id + 1) * 32] = 2.0
        noise = torch.randn((cnt, 768), generator=gen) * 0.25
        feats_list.append(base.unsqueeze(0) + noise)
        labels_list.extend([cls_id] * cnt)
        for i in range(cnt):
            p = path.parent / split / f"{FIVE_CLASS_ID2LABEL[cls_id]}_{i}.jpg"
            rel_paths.append(str(p))
            abs_paths.append(str(p.resolve()).lower())

    payload = {
        "features": torch.cat(feats_list, dim=0),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "image_paths": rel_paths,
        "absolute_paths": abs_paths,
        "id2label": dict(FIVE_CLASS_ID2LABEL),
        "model_id": "introvoyz045/Trash-Net",
        "pooling": "mean_last_hidden_state",
        "feature_dim": 768,
        "split": split,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def test_class_weights_only_computed_when_imbalanced():
    """Verify class weights activate for imbalanced distributions and stay off when balanced."""
    balanced = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    w_bal, info_bal = compute_class_weights_if_justified(balanced)
    assert w_bal is None
    assert info_bal["used"] is False

    imbalanced = torch.tensor([0] * 10 + [1] * 10 + [2] * 25 + [3] * 12 + [4] * 30)
    w_imb, info_imb = compute_class_weights_if_justified(imbalanced)
    assert w_imb is not None
    assert w_imb.shape == (5,)
    assert info_imb["used"] is True
    assert w_imb[0] > w_imb[4]


def test_training_updates_only_head_saves_checkpoint_and_is_reproducible(tmp_path):
    """Verify head training, checkpoint save/load, early stopping, and seed=42 reproducibility."""
    cache_dir = tmp_path / "cache"
    _make_separable_cache(cache_dir / "train_features.pt", "train", [12, 10, 20, 14, 24], seed=101)
    _make_separable_cache(cache_dir / "validation_features.pt", "validation", [4, 4, 5, 4, 6], seed=202)

    test_csv = tmp_path / "five_class_predictions.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "confidence", "inference_time_ms", "correct"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(tmp_path / "held_out_test.jpg"),
                "true_label": "cardboard",
                "predicted_label": "cardboard",
                "confidence": "0.95",
                "inference_time_ms": "10.0",
                "correct": "True",
            }
        )

    out_a = train_classifier_head(
        cache_dir=cache_dir,
        checkpoint_dir=tmp_path / "ckpt_a",
        output_dir=tmp_path / "out_a",
        test_csv_path=test_csv,
        max_epochs=15,
        patience=5,
        batch_size=16,
        seed=42,
        num_threads=2,
    )
    out_b = train_classifier_head(
        cache_dir=cache_dir,
        checkpoint_dir=tmp_path / "ckpt_b",
        output_dir=tmp_path / "out_b",
        test_csv_path=test_csv,
        max_epochs=15,
        patience=5,
        batch_size=16,
        seed=42,
        num_threads=2,
    )

    for p in out_a["artifacts"].values():
        assert p.exists() and p.stat().st_size > 0

    assert out_a["best_val_macro_f1"] > 0.80
    assert out_a["class_weight_info"]["used"] is True

    # Reproducibility check: identical checkpoints and histories
    head_a, ckpt_a = load_trained_head_checkpoint(out_a["artifacts"]["best_checkpoint"])
    head_b, ckpt_b = load_trained_head_checkpoint(out_b["artifacts"]["best_checkpoint"])
    assert ckpt_a["best_epoch"] == ckpt_b["best_epoch"]
    assert ckpt_a["best_val_macro_f1"] == ckpt_b["best_val_macro_f1"]
    assert ckpt_a["id2label"] == FIVE_CLASS_ID2LABEL
    for pa, pb in zip(head_a.parameters(), head_b.parameters()):
        assert torch.equal(pa, pb)

    # Verify head weights actually changed from initial seed=42 weights
    fresh_head = FiveClassWasteHead(seed=42)
    changed = any(
        not torch.equal(p_trained, p_init)
        for p_trained, p_init in zip(head_a.parameters(), fresh_head.parameters())
    )
    assert changed

    # Check history CSV and class_mapping.json schemas
    with out_a["artifacts"]["training_history_csv"].open("r", encoding="utf-8") as handle:
        hist_rows = list(csv.DictReader(handle))
    assert list(hist_rows[0].keys()) == HISTORY_COLUMNS
    assert len(hist_rows) == out_a["epochs_completed"]

    cmap = json.loads(out_a["artifacts"]["class_mapping_json"].read_text(encoding="utf-8"))
    assert cmap["id2label"] == {str(k): v for k, v in FIVE_CLASS_ID2LABEL.items()}
    assert out_a["artifacts"]["training_report_txt"].exists()
    assert out_a["best_val_confusion_matrix"].shape == (5, 5)
    assert set(out_a["best_val_per_class"].keys()) == set(FIVE_CLASS_ID2LABEL.values())
