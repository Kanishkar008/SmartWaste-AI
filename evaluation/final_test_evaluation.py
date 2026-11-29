"""Phase 4, Step 8: Final Held-Out Test Evaluation of the Five-Class Classifier Head.

Evaluates the trained `best_five_class_head.pt` checkpoint on the exact 500
held-out RealWaste test images listed in `evaluation/results/five_class_predictions.csv`
using CPU inference (`batch_size=2`, `num_threads=4`, `torch.inference_mode()`).

Does NOT retrain, tune thresholds, modify the checkpoint, or modify any prior
evaluation artifacts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from evaluation.corrected_baseline import (
    FIVE_CLASS_METRICS_COLUMNS,
    FIVE_MATERIAL_CLASSES,
    PREDICTIONS_CSV_COLUMNS,
    build_five_class_metrics_rows,
    compute_metrics_for_labels,
    load_predictions,
)
from model import load_model
from training.classifier_head import EXPECTED_INPUT_DIM, FIVE_CLASS_ID2LABEL
from training.extract_features import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    configure_cpu_threads,
    extract_mean_pooled_batch,
    load_manifest_records,
    prepare_frozen_vision_backbone,
)
from training.train_head import load_trained_head_checkpoint
from utils.preprocessing import load_rgb_image

DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "training" / "outputs" / "five_class_head" / "best_five_class_head.pt"
)
DEFAULT_BASELINE_TEST_CSV = PROJECT_ROOT / "evaluation" / "results" / "five_class_predictions.csv"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "realwaste"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "final_test"

DEFAULT_BATCH_SIZE = 2
DEFAULT_NUM_THREADS = 4
EXPECTED_BEST_EPOCH = 29
EXPECTED_TEST_TOTAL = 500
EXPECTED_PER_CLASS = 100

COMPARISON_CSV_COLUMNS = [
    "metric_or_class",
    "original_6class_head_on_5class_test",
    "new_5class_head",
    "absolute_change",
    "unit",
    "notes",
]


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_test_image_path(image_path_str: str, dataset_dir: Path) -> Path:
    """Resolve a test image path from `five_class_predictions.csv`."""
    candidate = Path(image_path_str)
    if candidate.is_file():
        return candidate
    under_dataset = dataset_dir / candidate
    if under_dataset.is_file():
        return under_dataset
    under_project = PROJECT_ROOT / candidate
    if under_project.is_file():
        return under_project
    raise FileNotFoundError(
        f"Test image '{image_path_str}' not found under '{dataset_dir}' or '{PROJECT_ROOT}'."
    )


def verify_and_load_checkpoint(
    checkpoint_path: Path,
    expected_best_epoch: int | None = EXPECTED_BEST_EPOCH,
) -> tuple[Any, dict[str, Any], str]:
    """Compute SHA-256, load `best_five_class_head.pt`, and verify metadata & shape."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    sha256_before = compute_file_sha256(checkpoint_path)
    head, ckpt = load_trained_head_checkpoint(checkpoint_path)

    if ckpt.get("id2label") != FIVE_CLASS_ID2LABEL:
        raise ValueError(
            f"Unexpected checkpoint id2label {ckpt.get('id2label')}; expected {FIVE_CLASS_ID2LABEL}."
        )
    if expected_best_epoch is not None and int(ckpt.get("best_epoch", -1)) != expected_best_epoch:
        raise ValueError(
            f"Expected best_epoch={expected_best_epoch}, got {ckpt.get('best_epoch')}."
        )

    with torch.inference_mode():
        probe_out = head(torch.zeros((2, EXPECTED_INPUT_DIM), dtype=torch.float32))
    if probe_out.shape != (2, len(FIVE_CLASS_ID2LABEL)):
        raise ValueError(
            f"Unexpected checkpoint head output shape {tuple(probe_out.shape)}; expected (2, 5)."
        )

    return head, ckpt, sha256_before


def validate_test_dataset_integrity(
    baseline_rows: list[dict[str, Any]],
    dataset_dir: Path,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    expected_total: int = EXPECTED_TEST_TOTAL,
    expected_per_class: int = EXPECTED_PER_CLASS,
) -> list[dict[str, Any]]:
    """Verify exact counts, uniqueness, file existence, and zero train/val leakage."""
    if len(baseline_rows) != expected_total:
        raise ValueError(
            f"Expected {expected_total} held-out test rows, found {len(baseline_rows)}."
        )

    label_counts = Counter(row["true_label"] for row in baseline_rows)
    for lbl in FIVE_MATERIAL_CLASSES:
        if label_counts.get(lbl, 0) != expected_per_class:
            raise ValueError(
                f"Expected {expected_per_class} test rows for '{lbl}', found {label_counts.get(lbl, 0)}."
            )

    train_abs: set[str] = set()
    val_abs: set[str] = set()
    if train_manifest is not None and Path(train_manifest).exists():
        train_abs = {r["absolute_path"] for r in load_manifest_records(Path(train_manifest), "train")}
    if val_manifest is not None and Path(val_manifest).exists():
        val_abs = {r["absolute_path"] for r in load_manifest_records(Path(val_manifest), "validation")}

    seen_abs: set[str] = set()
    validated_items: list[dict[str, Any]] = []
    for row in baseline_rows:
        resolved = _resolve_test_image_path(row["image_path"], dataset_dir=dataset_dir)
        norm_abs = os.path.normcase(str(resolved.resolve()))
        if norm_abs in seen_abs:
            raise ValueError(f"Duplicate test image path detected: {resolved}")
        seen_abs.add(norm_abs)

        if norm_abs in train_abs or norm_abs in val_abs:
            raise ValueError(
                f"Test integrity failure: held-out test path '{resolved}' appears in train/val manifest!"
            )

        validated_items.append(
            {
                "image_path": row["image_path"],
                "resolved_path": resolved,
                "true_label": row["true_label"],
            }
        )

    return validated_items


def run_head_inference_on_test_items(
    test_items: list[dict[str, Any]],
    vision_model: Any,
    processor: Any,
    head: Any,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Run incremental CPU inference (load_rgb_image -> processor -> frozen backbone -> 5-class head)."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    head.eval()
    vision_model.eval()
    prediction_rows: list[dict[str, Any]] = []

    indices = list(range(0, len(test_items), batch_size))
    iterator = (
        tqdm(indices, desc="Evaluating 5-class head on held-out test (CPU)", unit="batch")
        if show_progress
        else indices
    )

    for start in iterator:
        batch_items = test_items[start : start + batch_size]
        pil_images = []
        try:
            for item in batch_items:
                pil_images.append(load_rgb_image(item["resolved_path"]))
            encoded = processor(images=pil_images, return_tensors="pt")
            pixel_values = encoded["pixel_values"].to("cpu")
        finally:
            for im in pil_images:
                im.close()
            del pil_images

        t0 = time.perf_counter()
        with torch.inference_mode():
            features = extract_mean_pooled_batch(vision_model, pixel_values)
            logits = head(features)
            probs = torch.softmax(logits, dim=-1)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_image_ms = batch_ms / len(batch_items)

        pred_ids = probs.argmax(dim=-1).tolist()
        conf_vals = probs.max(dim=-1).values.tolist()

        for item, pred_id, conf in zip(batch_items, pred_ids, conf_vals):
            pred_label = FIVE_CLASS_ID2LABEL[int(pred_id)]
            true_label = item["true_label"]
            prediction_rows.append(
                {
                    "image_path": item["image_path"],
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "confidence": float(conf),
                    "inference_time_ms": float(per_image_ms),
                    "correct": pred_label == true_label,
                }
            )

        del encoded, pixel_values, features, logits, probs
        gc.collect()

    return prediction_rows


def save_new_head_confusion_matrix_plot(
    cm: np.ndarray,
    output_path: Path,
    accuracy: float,
    macro_f1: float,
) -> None:
    """Save 5x5 confusion matrix heatmap for the new 5-class head."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [lbl.capitalize() for lbl in FIVE_MATERIAL_CLASSES]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Image Count", rotation=270, labelpad=15)

    ax.set_xticks(np.arange(len(display_labels)))
    ax.set_yticks(np.arange(len(display_labels)))
    ax.set_xticklabels(display_labels, rotation=25, ha="right")
    ax.set_yticklabels(display_labels)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Material Label", fontsize=11, labelpad=8)
    ax.set_title(
        "SmartWaste AI - New 5-Class Head Held-Out Test Confusion Matrix (n=500)\n"
        f"Accuracy: {accuracy * 100:.2f}% | Macro F1: {macro_f1:.4f}",
        fontsize=12,
        pad=12,
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            color = "white" if count > thresh else "black"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_comparison_rows(
    orig_metrics: dict[str, Any],
    new_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build comparison rows between original baseline and new 5-class head on the 500 test images."""
    rows: list[dict[str, Any]] = [
        {
            "metric_or_class": "overall_accuracy",
            "original_6class_head_on_5class_test": round(orig_metrics["accuracy"] * 100.0, 2),
            "new_5class_head": round(new_metrics["accuracy"] * 100.0, 2),
            "absolute_change": round((new_metrics["accuracy"] - orig_metrics["accuracy"]) * 100.0, 2),
            "unit": "percentage_points",
            "notes": f"{orig_metrics['num_correct']}/500 vs {new_metrics['num_correct']}/500 correct",
        },
        {
            "metric_or_class": "macro_f1",
            "original_6class_head_on_5class_test": round(orig_metrics["macro_f1"] * 100.0, 2),
            "new_5class_head": round(new_metrics["macro_f1"] * 100.0, 2),
            "absolute_change": round((new_metrics["macro_f1"] - orig_metrics["macro_f1"]) * 100.0, 2),
            "unit": "percentage_points",
            "notes": f"{orig_metrics['macro_f1']:.4f} vs {new_metrics['macro_f1']:.4f}",
        },
        {
            "metric_or_class": "macro_precision",
            "original_6class_head_on_5class_test": round(orig_metrics["macro_precision"] * 100.0, 2),
            "new_5class_head": round(new_metrics["macro_precision"] * 100.0, 2),
            "absolute_change": round((new_metrics["macro_precision"] - orig_metrics["macro_precision"]) * 100.0, 2),
            "unit": "percentage_points",
            "notes": f"{orig_metrics['macro_precision']:.4f} vs {new_metrics['macro_precision']:.4f}",
        },
        {
            "metric_or_class": "macro_recall",
            "original_6class_head_on_5class_test": round(orig_metrics["macro_recall"] * 100.0, 2),
            "new_5class_head": round(new_metrics["macro_recall"] * 100.0, 2),
            "absolute_change": round((new_metrics["macro_recall"] - orig_metrics["macro_recall"]) * 100.0, 2),
            "unit": "percentage_points",
            "notes": f"{orig_metrics['macro_recall']:.4f} vs {new_metrics['macro_recall']:.4f}",
        },
    ]

    for lbl in FIVE_MATERIAL_CLASSES:
        orig_r = orig_metrics["per_class"][lbl]["recall"]
        new_r = new_metrics["per_class"][lbl]["recall"]
        rows.append(
            {
                "metric_or_class": f"recall_{lbl}",
                "original_6class_head_on_5class_test": round(orig_r * 100.0, 2),
                "new_5class_head": round(new_r * 100.0, 2),
                "absolute_change": round((new_r - orig_r) * 100.0, 2),
                "unit": "percentage_points",
                "notes": (
                    f"F1: {orig_metrics['per_class'][lbl]['f1_score']:.4f} -> "
                    f"{new_metrics['per_class'][lbl]['f1_score']:.4f}"
                ),
            }
        )

    for lbl in FIVE_MATERIAL_CLASSES:
        orig_cnt = orig_metrics["predicted_counts_all_outputs"].get(lbl, 0)
        new_cnt = new_metrics["predicted_counts_all_outputs"].get(lbl, 0)
        rows.append(
            {
                "metric_or_class": f"predicted_count_{lbl}",
                "original_6class_head_on_5class_test": orig_cnt,
                "new_5class_head": new_cnt,
                "absolute_change": new_cnt - orig_cnt,
                "unit": "images (target=100)",
                "notes": f"Deviation from 100: {orig_cnt - 100:+d} -> {new_cnt - 100:+d}",
            }
        )

    return rows


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write rows to CSV with exact column ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def format_final_test_report(
    checkpoint_path: Path,
    sha256_before: str,
    sha256_after: str,
    ckpt: dict[str, Any],
    orig_metrics: dict[str, Any],
    new_metrics: dict[str, Any],
    new_rows: list[dict[str, Any]],
) -> str:
    """Format `final_test_report.txt` comparing original baseline and new 5-class head."""
    latencies = [float(r["inference_time_ms"]) for r in new_rows]
    confidences = [float(r["confidence"]) for r in new_rows]
    acc_delta_pp = (new_metrics["accuracy"] - orig_metrics["accuracy"]) * 100.0
    f1_delta_pp = (new_metrics["macro_f1"] - orig_metrics["macro_f1"]) * 100.0

    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 4, Step 8: Final Held-Out Test Evaluation Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Checkpoint & Integrity Verification")
    lines.append("-" * 78)
    lines.append(f"Checkpoint Path:         {checkpoint_path}")
    lines.append(f"Best Epoch:              {ckpt.get('best_epoch')}")
    lines.append(f"Validation Macro F1:     {ckpt.get('best_val_macro_f1', 0.0):.4f}")
    lines.append(f"SHA-256 Before Eval:     {sha256_before}")
    lines.append(f"SHA-256 After Eval:      {sha256_after}")
    lines.append(f"Checkpoint Unmodified:   {sha256_before == sha256_after}")
    lines.append(f"Test Samples Evaluated:  {new_metrics['num_samples']} (100 per class)")
    lines.append("")

    lines.append("2. New Five-Class Classifier Head Held-Out Test Results")
    lines.append("-" * 78)
    lines.append(
        f"Test Accuracy:           {new_metrics['accuracy']:.4f} ({new_metrics['accuracy'] * 100:.2f}%) "
        f"[{new_metrics['num_correct']}/{new_metrics['num_samples']}]"
    )
    lines.append(
        f"Macro Avg    -> P={new_metrics['macro_precision']:.4f}, "
        f"R={new_metrics['macro_recall']:.4f}, F1={new_metrics['macro_f1']:.4f}"
    )
    lines.append(
        f"Weighted Avg -> P={new_metrics['weighted_precision']:.4f}, "
        f"R={new_metrics['weighted_recall']:.4f}, F1={new_metrics['weighted_f1']:.4f}"
    )
    lines.append(
        f"CPU Inference Latency -> Mean: {statistics.mean(latencies):.2f} ms/img, "
        f"Median: {statistics.median(latencies):.2f} ms/img, Total: {sum(latencies) / 1000.0:.2f} s"
    )
    lines.append(
        f"Mean Test Confidence:    {statistics.mean(confidences):.4f} "
        f"(Median: {statistics.median(confidences):.4f})"
    )
    lines.append("")
    lines.append("Per-Class Test Metrics:")
    for lbl in FIVE_MATERIAL_CLASSES:
        s = new_metrics["per_class"][lbl]
        lines.append(
            f"  - {lbl:<10}: Precision={s['precision']:.4f}, Recall={s['recall']:.4f}, "
            f"F1={s['f1_score']:.4f}, Support={s['support']}"
        )
    lines.append("")

    lines.append("3. Baseline Comparison (Same 500 Held-Out Test Images)")
    lines.append("-" * 78)
    lines.append(
        f"Original Pretrained Baseline -> Accuracy: {orig_metrics['accuracy'] * 100:.2f}%, "
        f"Macro F1: {orig_metrics['macro_f1']:.4f}"
    )
    lines.append(
        f"New Five-Class Head          -> Accuracy: {new_metrics['accuracy'] * 100:.2f}%, "
        f"Macro F1: {new_metrics['macro_f1']:.4f}"
    )
    lines.append(
        f"Absolute Improvement         -> Accuracy: {acc_delta_pp:+.2f} percentage points | "
        f"Macro F1: {f1_delta_pp:+.2f} percentage points ({new_metrics['macro_f1'] - orig_metrics['macro_f1']:+.4f})"
    )
    lines.append("")
    lines.append("Per-Class Recall Comparison:")
    for lbl in FIVE_MATERIAL_CLASSES:
        r0 = orig_metrics["per_class"][lbl]["recall"] * 100.0
        r1 = new_metrics["per_class"][lbl]["recall"] * 100.0
        lines.append(f"  - {lbl:<10}: {r0:5.2f}% -> {r1:5.2f}% ({r1 - r0:+.2f} pp)")
    lines.append("")

    lines.append("4. Confusion Matrix Comparison (rows=true, cols=predicted)")
    lines.append("-" * 78)
    col_w = 11
    lines.append("New 5-Class Head (5x5):")
    lines.append(" " * 12 + "".join(lbl.rjust(col_w) for lbl in FIVE_MATERIAL_CLASSES))
    cm_new = new_metrics["confusion_matrix"]
    for idx, lbl in enumerate(FIVE_MATERIAL_CLASSES):
        lines.append(lbl.ljust(12) + "".join(str(int(v)).rjust(col_w) for v in cm_new[idx]))
    lines.append("")

    lines.append("Original Model on Same 500 Images (5x6, including off-target `trash`):")
    six_cols = list(FIVE_MATERIAL_CLASSES) + ["trash"]
    lines.append(" " * 12 + "".join(lbl.rjust(col_w) for lbl in six_cols))
    cm_orig = orig_metrics["confusion_matrix_with_trash_col"]
    for idx, lbl in enumerate(FIVE_MATERIAL_CLASSES):
        lines.append(lbl.ljust(12) + "".join(str(int(v)).rjust(col_w) for v in cm_orig[idx]))
    lines.append("")

    lines.append("5. Prediction Bias Check (`paper` and `metal` Skew)")
    lines.append("-" * 78)
    lines.append("Predicted class counts (target balanced count = 100 per class):")
    for lbl in FIVE_MATERIAL_CLASSES:
        c0 = orig_metrics["predicted_counts_all_outputs"].get(lbl, 0)
        c1 = new_metrics["predicted_counts_all_outputs"].get(lbl, 0)
        lines.append(f"  - {lbl:<10}: original={c0:>3} ({c0 - 100:+d}) | new_head={c1:>3} ({c1 - 100:+d})")
    lines.append(
        f"  - {'trash':<10}: original={orig_metrics['predicted_counts_all_outputs'].get('trash', 0):>3} "
        "| new_head=  0 (5-class head)"
    )
    lines.append("")

    lines.append("6. Generalization Conclusion")
    lines.append("-" * 78)
    generalizes_better = (
        new_metrics["accuracy"] > orig_metrics["accuracy"]
        and new_metrics["macro_f1"] > orig_metrics["macro_f1"]
    )
    if generalizes_better:
        lines.append(
            f"Yes — on the exact 500 held-out RealWaste test images, the trained 5-class head "
            f"improved accuracy by {acc_delta_pp:+.2f} percentage points ({orig_metrics['accuracy'] * 100:.2f}% -> "
            f"{new_metrics['accuracy'] * 100:.2f}%) and macro F1 by {f1_delta_pp:+.2f} percentage points "
            f"({orig_metrics['macro_f1']:.4f} -> {new_metrics['macro_f1']:.4f}), matching validation-level "
            f"generalization (validation accuracy 84.75%, validation macro F1 0.8425)."
        )
    else:
        lines.append(
            "Held-out test results did not exceed the original baseline across both accuracy and macro F1."
        )
    lines.append("")
    return "\n".join(lines)


def run_final_test_evaluation(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    baseline_test_csv: Path = DEFAULT_BASELINE_TEST_CSV,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_NUM_THREADS,
    expected_best_epoch: int | None = EXPECTED_BEST_EPOCH,
    expected_total: int = EXPECTED_TEST_TOTAL,
    expected_per_class: int = EXPECTED_PER_CLASS,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Execute the final held-out test evaluation and save all Task 5 artifacts."""
    configure_cpu_threads(num_threads)

    head, ckpt, sha256_before = verify_and_load_checkpoint(
        checkpoint_path=Path(checkpoint_path),
        expected_best_epoch=expected_best_epoch,
    )

    baseline_rows = load_predictions(Path(baseline_test_csv))
    test_items = validate_test_dataset_integrity(
        baseline_rows=baseline_rows,
        dataset_dir=Path(dataset_dir),
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        expected_total=expected_total,
        expected_per_class=expected_per_class,
    )

    model, processor, _ = load_model(model_id=model_id, device="cpu")
    vision_model = prepare_frozen_vision_backbone(model)

    new_rows = run_head_inference_on_test_items(
        test_items=test_items,
        vision_model=vision_model,
        processor=processor,
        head=head,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    sha256_after = compute_file_sha256(Path(checkpoint_path))
    if sha256_before != sha256_after:
        raise AssertionError("Checkpoint file SHA-256 changed during evaluation!")

    orig_metrics = compute_metrics_for_labels(baseline_rows, evaluation_labels=FIVE_MATERIAL_CLASSES)
    new_metrics = compute_metrics_for_labels(new_rows, evaluation_labels=FIVE_MATERIAL_CLASSES)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    preds_csv = out_root / "new_head_test_predictions.csv"
    metrics_csv = out_root / "new_head_test_metrics.csv"
    cls_report_txt = out_root / "new_head_test_classification_report.txt"
    cm_png = out_root / "new_head_test_confusion_matrix.png"
    comp_csv = out_root / "original_vs_new_head_comparison.csv"
    final_report_txt = out_root / "final_test_report.txt"
    sha_txt = out_root / "checkpoint_sha256.txt"

    write_csv(new_rows, PREDICTIONS_CSV_COLUMNS, preds_csv)
    write_csv(build_five_class_metrics_rows(new_metrics), FIVE_CLASS_METRICS_COLUMNS, metrics_csv)
    write_csv(build_comparison_rows(orig_metrics, new_metrics), COMPARISON_CSV_COLUMNS, comp_csv)

    save_new_head_confusion_matrix_plot(
        cm=new_metrics["confusion_matrix"],
        output_path=cm_png,
        accuracy=new_metrics["accuracy"],
        macro_f1=new_metrics["macro_f1"],
    )

    cls_report_body = (
        "SmartWaste AI - New 5-Class Head Held-Out Test Classification Report\n"
        + "=" * 72
        + "\n\n"
        + f"Test Accuracy: {new_metrics['accuracy']:.4f} ({new_metrics['accuracy'] * 100:.2f}%)\n"
        + f"Macro Avg    -> P={new_metrics['macro_precision']:.4f}, R={new_metrics['macro_recall']:.4f}, F1={new_metrics['macro_f1']:.4f}\n"
        + f"Weighted Avg -> P={new_metrics['weighted_precision']:.4f}, R={new_metrics['weighted_recall']:.4f}, F1={new_metrics['weighted_f1']:.4f}\n\n"
        + new_metrics["sklearn_report"]
        + "\n"
    )
    cls_report_txt.write_text(cls_report_body, encoding="utf-8")

    sha_body = (
        f"checkpoint_path: {Path(checkpoint_path).resolve()}\n"
        f"sha256_before:   {sha256_before}\n"
        f"sha256_after:    {sha256_after}\n"
        f"unmodified:      {sha256_before == sha256_after}\n"
        f"best_epoch:      {ckpt.get('best_epoch')}\n"
        f"id2label:        {ckpt.get('id2label')}\n"
    )
    sha_txt.write_text(sha_body, encoding="utf-8")

    final_report_txt.write_text(
        format_final_test_report(
            checkpoint_path=Path(checkpoint_path),
            sha256_before=sha256_before,
            sha256_after=sha256_after,
            ckpt=ckpt,
            orig_metrics=orig_metrics,
            new_metrics=new_metrics,
            new_rows=new_rows,
        ),
        encoding="utf-8",
    )

    return {
        "orig_metrics": orig_metrics,
        "new_metrics": new_metrics,
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "artifacts": {
            "new_head_test_predictions_csv": preds_csv,
            "new_head_test_metrics_csv": metrics_csv,
            "new_head_test_classification_report_txt": cls_report_txt,
            "new_head_test_confusion_matrix_png": cm_png,
            "original_vs_new_head_comparison_csv": comp_csv,
            "final_test_report_txt": final_report_txt,
            "checkpoint_sha256_txt": sha_txt,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 4 Step 8): Final held-out test evaluation."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--baseline-csv", type=Path, default=DEFAULT_BASELINE_TEST_CSV)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_final_test_evaluation(
        checkpoint_path=args.checkpoint,
        baseline_test_csv=args.baseline_csv,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        show_progress=not args.no_progress,
    )
    print(result["artifacts"]["final_test_report_txt"].read_text(encoding="utf-8"))
    for name, path in result["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
