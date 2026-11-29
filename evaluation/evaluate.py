"""Phase 2: Independent evaluation of SmartWaste AI on the UCI RealWaste dataset.

Reuses the Phase 1 model loading, validation, preprocessing, and prediction
pipeline (`load_model`, `load_rgb_image`, `preprocess_image`, `predict_image`)
without modifying model weights, labels, or thresholds.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm

# Ensure project root is importable when executed as `python evaluation/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIDENCE_THRESHOLD, EXPECTED_CATEGORIES, MODEL_ID
from model import load_model
from utils.prediction import predict_image
from utils.preprocessing import ImagePreprocessingError, load_rgb_image, preprocess_image

# RealWaste six-class closed-set mapping.
# Note: `Miscellaneous Trash -> trash` is a provisional mapping requiring manual inspection.
CLOSED_SET_MAPPING: dict[str, str] = {
    "Cardboard": "cardboard",
    "Glass": "glass",
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
    "Miscellaneous Trash": "trash",
}

# Three unsupported RealWaste categories excluded from six-class accuracy calculations.
OOD_CATEGORIES: tuple[str, ...] = (
    "Food Organics",
    "Textile Trash",
    "Vegetation",
)

DEFAULT_SAMPLES_PER_CLASS = 100
DEFAULT_RANDOM_STATE = 42
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
IGNORED_FILENAMES = {".ds_store", "thumbs.db", "desktop.ini"}

PREDICTIONS_CSV_COLUMNS = [
    "image_path",
    "true_label",
    "predicted_label",
    "confidence",
    "inference_time_ms",
    "correct",
]

OOD_CSV_COLUMNS = [
    "image_path",
    "ood_category",
    "predicted_label",
    "confidence",
    "inference_time_ms",
    "confident_prediction",
]


def _format_relative_path(path: Path, root: Path) -> str:
    """Return a clean POSIX path relative to `root` when possible."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def find_category_directories(
    dataset_dir: Path,
    category_names: Iterable[str],
) -> dict[str, Path]:
    """Locate each expected category subdirectory under `dataset_dir`."""
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    all_dirs = [p for p in dataset_root.rglob("*") if p.is_dir()]
    resolved: dict[str, Path] = {}

    for category in category_names:
        exact_matches = [d for d in all_dirs if d.name == category]
        if not exact_matches:
            exact_matches = [d for d in all_dirs if d.name.lower() == category.lower()]

        if not exact_matches:
            raise FileNotFoundError(
                f"Could not find category folder '{category}' under '{dataset_root}'."
            )
        if len(exact_matches) > 1:
            raise ValueError(
                f"Found multiple folders named '{category}' under '{dataset_root}': "
                f"{[str(m) for m in exact_matches]}"
            )
        resolved[category] = exact_matches[0]

    return resolved


def collect_and_validate_images(
    category_dirs: dict[str, Path],
    dataset_root: Path,
    show_progress: bool = False,
) -> tuple[dict[str, list[Path]], list[dict[str, str]], dict[str, dict[str, int]]]:
    """Recursively discover files in category directories and validate image readability.

    Uses Phase 1 `load_rgb_image()` so unreadable or corrupted files are detected
    and recorded without failing the entire scan.
    """
    readable_by_category: dict[str, list[Path]] = {}
    failed_files: list[dict[str, str]] = []
    folder_counts: dict[str, dict[str, int]] = {}

    for category, folder in category_dirs.items():
        candidate_files = sorted(
            (
                p
                for p in folder.rglob("*")
                if p.is_file() and p.name.lower() not in IGNORED_FILENAMES
            ),
            key=lambda p: _format_relative_path(p, dataset_root),
        )

        readable: list[Path] = []
        failed_in_cat = 0
        iterator = (
            tqdm(candidate_files, desc=f"Validating {category}", leave=False)
            if show_progress
            else candidate_files
        )

        for file_path in iterator:
            try:
                img = load_rgb_image(file_path)
                img.close()
                readable.append(file_path)
            except (FileNotFoundError, ImagePreprocessingError, OSError) as exc:
                failed_in_cat += 1
                failed_files.append(
                    {
                        "category": category,
                        "image_path": _format_relative_path(file_path, dataset_root),
                        "error": str(exc),
                    }
                )

        readable_by_category[category] = readable
        folder_counts[category] = {
            "total_files": len(candidate_files),
            "readable_files": len(readable),
            "failed_files": failed_in_cat,
        }

    return readable_by_category, failed_files, folder_counts


def sample_balanced_images(
    readable_by_category: dict[str, list[Path]],
    samples_per_class: int = DEFAULT_SAMPLES_PER_CLASS,
    random_state: int = DEFAULT_RANDOM_STATE,
    dataset_root: Path | None = None,
) -> dict[str, list[Path]]:
    """Select an exact balanced random sample without replacement per category.

    Raises ValueError if any category has fewer than `samples_per_class` readable images;
    never silently duplicates images.
    """
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")

    rng = random.Random(random_state)
    sampled: dict[str, list[Path]] = {}

    for category in sorted(readable_by_category.keys()):
        paths = list(readable_by_category[category])
        if dataset_root is not None:
            paths = sorted(paths, key=lambda p: _format_relative_path(p, dataset_root))
        else:
            paths = sorted(paths, key=lambda p: p.as_posix())

        if len(paths) < samples_per_class:
            raise ValueError(
                f"Category '{category}' has only {len(paths)} readable images, "
                f"fewer than requested {samples_per_class}. Refusing to duplicate images."
            )

        sampled[category] = rng.sample(paths, k=samples_per_class)

    return sampled


def _sample_optional_ood_images(
    readable_by_category: dict[str, list[Path]],
    ood_samples_per_class: int | None,
    random_state: int,
    dataset_root: Path,
) -> dict[str, list[Path]]:
    """Return all OOD images (if None) or a balanced sample without replacement."""
    if ood_samples_per_class is None:
        return {
            category: sorted(paths, key=lambda p: _format_relative_path(p, dataset_root))
            for category, paths in readable_by_category.items()
        }
    return sample_balanced_images(
        readable_by_category,
        samples_per_class=ood_samples_per_class,
        random_state=random_state,
        dataset_root=dataset_root,
    )


def _run_inference_on_path(
    image_path: Path,
    model: Any,
    processor: Any,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Run Phase 1 preprocessing + CPU inference while keeping progress output clean."""
    # Explicit validation with Phase 1 preprocess_image and predict_image
    # (predict_image itself executes preprocess_image + torch.inference_mode on CPU).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return predict_image(
            image_input=image_path,
            model=model,
            processor=processor,
            device="cpu",
            confidence_threshold=confidence_threshold,
        )


def evaluate_closed_set(
    sampled_by_category: dict[str, list[Path]],
    class_mapping: dict[str, str],
    model: Any,
    processor: Any,
    dataset_root: Path,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Run CPU inference on the 6-class sampled RealWaste images."""
    items: list[tuple[str, str, Path]] = []
    for raw_category, true_label in class_mapping.items():
        for path in sampled_by_category.get(raw_category, []):
            items.append((raw_category, true_label, path))

    rows: list[dict[str, Any]] = []
    iterator = (
        tqdm(items, desc="Evaluating 6-class closed set (CPU)", unit="img")
        if show_progress
        else items
    )

    for _, true_label, image_path in iterator:
        result = _run_inference_on_path(
            image_path=image_path,
            model=model,
            processor=processor,
            confidence_threshold=confidence_threshold,
        )
        predicted_label = result["predicted_category"].strip().lower()
        confidence = float(result["confidence"])
        inference_time_ms = float(result["inference_time_ms"])
        correct = predicted_label == true_label

        rows.append(
            {
                "image_path": _format_relative_path(image_path, dataset_root),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "inference_time_ms": inference_time_ms,
                "correct": correct,
            }
        )

    return rows


def compute_closed_set_metrics(
    prediction_rows: list[dict[str, Any]],
    labels: tuple[str, ...] = EXPECTED_CATEGORIES,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute accuracy, per-class P/R/F1, macro/weighted averages, and confusion matrix."""
    if not prediction_rows:
        raise ValueError("Cannot compute metrics on an empty list of prediction rows.")

    y_true = [row["true_label"] for row in prediction_rows]
    y_pred = [row["predicted_label"] for row in prediction_rows]
    confidences = [float(row["confidence"]) for row in prediction_rows]
    latencies = [float(row["inference_time_ms"]) for row in prediction_rows]

    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        average=None,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    sklearn_report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        digits=4,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }

    low_conf_count = sum(1 for c in confidences if c < confidence_threshold)

    return {
        "num_samples": len(prediction_rows),
        "num_correct": sum(1 for row in prediction_rows if row["correct"]),
        "accuracy": acc,
        "per_class": per_class,
        "macro_avg": {
            "precision": float(macro_p),
            "recall": float(macro_r),
            "f1_score": float(macro_f1),
        },
        "weighted_avg": {
            "precision": float(weighted_p),
            "recall": float(weighted_r),
            "f1_score": float(weighted_f1),
        },
        "confusion_matrix": cm,
        "sklearn_report": sklearn_report,
        "mean_confidence": float(statistics.mean(confidences)),
        "median_confidence": float(statistics.median(confidences)),
        "low_confidence_count": low_conf_count,
        "low_confidence_rate": low_conf_count / len(prediction_rows),
        "mean_inference_time_ms": float(statistics.mean(latencies)),
        "median_inference_time_ms": float(statistics.median(latencies)),
        "total_inference_time_ms": float(sum(latencies)),
    }


def evaluate_ood_categories(
    ood_paths_by_category: dict[str, list[Path]],
    model: Any,
    processor: Any,
    dataset_root: Path,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    show_progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate the 3 unsupported RealWaste categories without counting them as 6-class accuracy."""
    items: list[tuple[str, Path]] = []
    for ood_category in sorted(ood_paths_by_category.keys()):
        for path in ood_paths_by_category[ood_category]:
            items.append((ood_category, path))

    rows: list[dict[str, Any]] = []
    iterator = (
        tqdm(items, desc="Evaluating unsupported OOD categories (CPU)", unit="img")
        if show_progress
        else items
    )

    for ood_category, image_path in iterator:
        result = _run_inference_on_path(
            image_path=image_path,
            model=model,
            processor=processor,
            confidence_threshold=confidence_threshold,
        )
        predicted_label = result["predicted_category"].strip().lower()
        confidence = float(result["confidence"])
        inference_time_ms = float(result["inference_time_ms"])

        rows.append(
            {
                "image_path": _format_relative_path(image_path, dataset_root),
                "ood_category": ood_category,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "inference_time_ms": inference_time_ms,
                "confident_prediction": confidence >= confidence_threshold,
            }
        )

    summary = summarize_ood_predictions(rows, confidence_threshold=confidence_threshold)
    return rows, summary


def summarize_ood_predictions(
    ood_rows: list[dict[str, Any]],
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Summarize predicted labels and overconfident incorrect behavior on OOD classes."""
    if not ood_rows:
        return {"total_samples": 0, "by_category": {}}

    all_confidences = [float(r["confidence"]) for r in ood_rows]
    overall_pred_counts = dict(Counter(r["predicted_label"] for r in ood_rows).most_common())

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r["ood_category"] for r in ood_rows}):
        cat_rows = [r for r in ood_rows if r["ood_category"] == category]
        confs = [float(r["confidence"]) for r in cat_rows]
        pred_counts = dict(Counter(r["predicted_label"] for r in cat_rows).most_common())
        ge_thresh = sum(1 for c in confs if c >= confidence_threshold)
        ge_80 = sum(1 for c in confs if c >= 0.80)
        ge_90 = sum(1 for c in confs if c >= 0.90)
        by_category[category] = {
            "count": len(cat_rows),
            "predicted_distribution": pred_counts,
            "mean_confidence": float(statistics.mean(confs)),
            "median_confidence": float(statistics.median(confs)),
            "min_confidence": float(min(confs)),
            "max_confidence": float(max(confs)),
            "confident_count_ge_threshold": ge_thresh,
            "confident_rate_ge_threshold": ge_thresh / len(cat_rows),
            "confident_count_ge_0_80": ge_80,
            "confident_count_ge_0_90": ge_90,
        }

    overall_ge_thresh = sum(1 for c in all_confidences if c >= confidence_threshold)
    overall_ge_80 = sum(1 for c in all_confidences if c >= 0.80)
    overall_ge_90 = sum(1 for c in all_confidences if c >= 0.90)

    return {
        "total_samples": len(ood_rows),
        "predicted_distribution": overall_pred_counts,
        "mean_confidence": float(statistics.mean(all_confidences)),
        "median_confidence": float(statistics.median(all_confidences)),
        "min_confidence": float(min(all_confidences)),
        "max_confidence": float(max(all_confidences)),
        "confident_count_ge_threshold": overall_ge_thresh,
        "confident_rate_ge_threshold": overall_ge_thresh / len(ood_rows),
        "confident_count_ge_0_80": overall_ge_80,
        "confident_count_ge_0_90": overall_ge_90,
        "by_category": by_category,
    }


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write evaluation rows to a CSV file with explicit column ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: tuple[str, ...] | list[str],
    output_path: Path,
    accuracy: float | None = None,
) -> None:
    """Render and save the confusion matrix heatmap to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [lbl.capitalize() for lbl in labels]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8.5, 7.0), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Image Count", rotation=270, labelpad=15)

    ax.set_xticks(np.arange(len(display_labels)))
    ax.set_yticks(np.arange(len(display_labels)))
    ax.set_xticklabels(display_labels, rotation=30, ha="right")
    ax.set_yticklabels(display_labels)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, labelpad=8)

    title = "SmartWaste AI - RealWaste 6-Class Confusion Matrix (CPU)"
    if accuracy is not None:
        title += f"\nOverall Accuracy: {accuracy * 100:.2f}%"
    ax.set_title(title, fontsize=12, pad=12)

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
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def format_evaluation_report(
    model_id: str,
    device_str: str,
    confidence_threshold: float,
    random_state: int,
    samples_per_class: int,
    ood_samples_per_class: int | None,
    closed_set_counts: dict[str, dict[str, int]],
    ood_counts: dict[str, dict[str, int]],
    failed_files: list[dict[str, str]],
    metrics: dict[str, Any],
    ood_summary: dict[str, Any],
    labels: tuple[str, ...] = EXPECTED_CATEGORIES,
) -> str:
    """Build the comprehensive Phase 2 classification and OOD evaluation report text."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 2 Independent Model Evaluation Report")
    lines.append("=" * 64)
    lines.append("")
    lines.append("1. Evaluation Metadata")
    lines.append("-" * 64)
    lines.append(f"Model ID: {model_id}")
    lines.append("Architecture: SiglipForImageClassification")
    lines.append("Processor: AutoImageProcessor")
    lines.append(f"Execution Device: {device_str}")
    lines.append(f"Confidence Threshold (untuned): {confidence_threshold:.2f}")
    lines.append(f"Sampling Seed (random_state): {random_state}")
    lines.append(f"Closed-Set Sample Size per Class: {samples_per_class} (total {metrics['num_samples']})")
    ood_sample_desc = "All readable images" if ood_samples_per_class is None else f"{ood_samples_per_class} per class"
    lines.append(f"OOD Sample Policy: {ood_sample_desc} (total {ood_summary.get('total_samples', 0)})")
    lines.append("")

    lines.append("2. Class Mapping & Dataset Counts")
    lines.append("-" * 64)
    lines.append("Closed-Set 6-Class Mapping:")
    for src_cat, dst_label in CLOSED_SET_MAPPING.items():
        counts = closed_set_counts.get(src_cat, {})
        note = " [PROVISIONAL MAPPING - requires manual inspection]" if src_cat == "Miscellaneous Trash" else ""
        lines.append(
            f"  {src_cat} -> {dst_label}{note} | "
            f"total={counts.get('total_files', 0)}, "
            f"readable={counts.get('readable_files', 0)}, "
            f"failed={counts.get('failed_files', 0)}, "
            f"sampled={samples_per_class}"
        )

    lines.append("")
    lines.append("Excluded Unsupported Categories (Out-of-Distribution Only):")
    for ood_cat in OOD_CATEGORIES:
        counts = ood_counts.get(ood_cat, {})
        eval_count = ood_summary.get("by_category", {}).get(ood_cat, {}).get("count", 0)
        lines.append(
            f"  {ood_cat} -> EXCLUDED from 6-class accuracy | "
            f"total={counts.get('total_files', 0)}, "
            f"readable={counts.get('readable_files', 0)}, "
            f"failed={counts.get('failed_files', 0)}, "
            f"evaluated={eval_count}"
        )

    lines.append("")
    lines.append("3. Image Readability Validation")
    lines.append("-" * 64)
    lines.append(f"Total Unreadable / Failed Files: {len(failed_files)}")
    if failed_files:
        for item in failed_files:
            lines.append(f"  - [{item['category']}] {item['image_path']}: {item['error']}")
    else:
        lines.append("  None")

    lines.append("")
    lines.append("4. Six-Class Closed-Set Performance")
    lines.append("-" * 64)
    lines.append(
        f"Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%) "
        f"[{metrics['num_correct']}/{metrics['num_samples']}]"
    )
    lines.append(
        f"Macro Avg    -> Precision: {metrics['macro_avg']['precision']:.4f}, "
        f"Recall: {metrics['macro_avg']['recall']:.4f}, "
        f"F1-score: {metrics['macro_avg']['f1_score']:.4f}"
    )
    lines.append(
        f"Weighted Avg -> Precision: {metrics['weighted_avg']['precision']:.4f}, "
        f"Recall: {metrics['weighted_avg']['recall']:.4f}, "
        f"F1-score: {metrics['weighted_avg']['f1_score']:.4f}"
    )
    lines.append(
        f"Confidence   -> Mean: {metrics['mean_confidence']:.4f}, "
        f"Median: {metrics['median_confidence']:.4f}, "
        f"Low-Confidence (<{confidence_threshold:.2f}): "
        f"{metrics['low_confidence_count']}/{metrics['num_samples']} "
        f"({metrics['low_confidence_rate'] * 100:.2f}%)"
    )
    lines.append(
        f"CPU Latency  -> Mean: {metrics['mean_inference_time_ms']:.2f} ms/img, "
        f"Median: {metrics['median_inference_time_ms']:.2f} ms/img, "
        f"Total Forward Pass Time: {metrics['total_inference_time_ms'] / 1000.0:.2f} s"
    )
    lines.append("")
    lines.append("Detailed Per-Class Classification Report:")
    lines.append(metrics["sklearn_report"].rstrip())
    lines.append("")

    lines.append("Confusion Matrix (rows = true label, cols = predicted label):")
    col_width = 11
    header = " " * 12 + "".join(lbl[:10].rjust(col_width) for lbl in labels)
    lines.append(header)
    cm = metrics["confusion_matrix"]
    for idx, true_lbl in enumerate(labels):
        row_str = true_lbl[:11].ljust(12) + "".join(str(int(val)).rjust(col_width) for val in cm[idx])
        lines.append(row_str)

    lines.append("")
    lines.append("5. Unsupported Categories (Out-of-Distribution) Analysis")
    lines.append("-" * 64)
    lines.append(
        "Note: Food Organics, Textile Trash, and Vegetation have no valid ground-truth class "
        "in this 6-class model. None of these predictions are counted as correct."
    )
    if ood_summary.get("total_samples", 0) == 0:
        lines.append("No OOD samples evaluated.")
    else:
        lines.append(f"Total OOD Samples Evaluated: {ood_summary['total_samples']}")
        lines.append(
            f"Overall OOD Confidence -> Mean: {ood_summary['mean_confidence']:.4f}, "
            f"Median: {ood_summary['median_confidence']:.4f}, "
            f"Min: {ood_summary['min_confidence']:.4f}, "
            f"Max: {ood_summary['max_confidence']:.4f}"
        )
        lines.append(
            f"Confident OOD Predictions (>= {confidence_threshold:.2f}): "
            f"{ood_summary['confident_count_ge_threshold']}/{ood_summary['total_samples']} "
            f"({ood_summary['confident_rate_ge_threshold'] * 100:.2f}%)"
        )
        lines.append(
            f"High-Confidence OOD Predictions -> >=0.80: {ood_summary['confident_count_ge_0_80']}/{ood_summary['total_samples']}, "
            f">=0.90: {ood_summary['confident_count_ge_0_90']}/{ood_summary['total_samples']}"
        )
        lines.append(f"Overall Predicted Label Distribution: {ood_summary['predicted_distribution']}")
        lines.append("")
        for ood_cat, cat_stats in ood_summary["by_category"].items():
            lines.append(f"  Category: {ood_cat} (n={cat_stats['count']})")
            lines.append(
                f"    Confidence: mean={cat_stats['mean_confidence']:.4f}, "
                f"median={cat_stats['median_confidence']:.4f}, "
                f"min={cat_stats['min_confidence']:.4f}, "
                f"max={cat_stats['max_confidence']:.4f}"
            )
            lines.append(
                f"    Confident Predictions (>={confidence_threshold:.2f}): "
                f"{cat_stats['confident_count_ge_threshold']}/{cat_stats['count']} "
                f"({cat_stats['confident_rate_ge_threshold'] * 100:.2f}%), "
                f">=0.80: {cat_stats['confident_count_ge_0_80']}, "
                f">=0.90: {cat_stats['confident_count_ge_0_90']}"
            )
            lines.append(f"    Predicted Label Breakdown: {cat_stats['predicted_distribution']}")

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    dataset_dir: Path,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    samples_per_class: int = DEFAULT_SAMPLES_PER_CLASS,
    ood_samples_per_class: int | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    model_id: str = MODEL_ID,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run the full Phase 2 closed-set and OOD evaluation on CPU and write artifacts."""
    dataset_root = Path(dataset_dir)
    results_root = Path(results_dir)
    results_root.mkdir(parents=True, exist_ok=True)

    # Load model and processor once on CPU using Phase 1 loader
    model, processor, resolved_device = load_model(model_id=model_id, device="cpu")

    # Locate and validate all 6 closed-set directories and 3 OOD directories
    closed_dirs = find_category_directories(dataset_root, CLOSED_SET_MAPPING.keys())
    ood_dirs = find_category_directories(dataset_root, OOD_CATEGORIES)

    closed_readable, closed_failed, closed_counts = collect_and_validate_images(
        closed_dirs, dataset_root=dataset_root, show_progress=show_progress
    )
    ood_readable, ood_failed, ood_counts = collect_and_validate_images(
        ood_dirs, dataset_root=dataset_root, show_progress=show_progress
    )
    all_failed = closed_failed + ood_failed

    # Balanced reproducible sample for 6-class evaluation (100/class, no duplication)
    sampled_closed = sample_balanced_images(
        closed_readable,
        samples_per_class=samples_per_class,
        random_state=random_state,
        dataset_root=dataset_root,
    )
    sampled_ood = _sample_optional_ood_images(
        ood_readable,
        ood_samples_per_class=ood_samples_per_class,
        random_state=random_state,
        dataset_root=dataset_root,
    )

    # Verify preprocessing pipeline compatibility on first sampled image via Phase 1 preprocess_image
    first_sample = next(iter(sampled_closed.values()))[0]
    _ = preprocess_image(first_sample, processor)

    # Run CPU inference
    closed_rows = evaluate_closed_set(
        sampled_by_category=sampled_closed,
        class_mapping=CLOSED_SET_MAPPING,
        model=model,
        processor=processor,
        dataset_root=dataset_root,
        confidence_threshold=confidence_threshold,
        show_progress=show_progress,
    )
    metrics = compute_closed_set_metrics(
        closed_rows,
        labels=EXPECTED_CATEGORIES,
        confidence_threshold=confidence_threshold,
    )

    ood_rows, ood_summary = evaluate_ood_categories(
        ood_paths_by_category=sampled_ood,
        model=model,
        processor=processor,
        dataset_root=dataset_root,
        confidence_threshold=confidence_threshold,
        show_progress=show_progress,
    )

    # Save artifacts under evaluation/results/
    predictions_csv_path = results_root / "predictions.csv"
    ood_csv_path = results_root / "ood_predictions.csv"
    report_path = results_root / "classification_report.txt"
    cm_path = results_root / "confusion_matrix.png"

    write_csv(closed_rows, PREDICTIONS_CSV_COLUMNS, predictions_csv_path)
    write_csv(ood_rows, OOD_CSV_COLUMNS, ood_csv_path)
    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        labels=EXPECTED_CATEGORIES,
        output_path=cm_path,
        accuracy=metrics["accuracy"],
    )

    report_text = format_evaluation_report(
        model_id=model_id,
        device_str=str(resolved_device),
        confidence_threshold=confidence_threshold,
        random_state=random_state,
        samples_per_class=samples_per_class,
        ood_samples_per_class=ood_samples_per_class,
        closed_set_counts=closed_counts,
        ood_counts=ood_counts,
        failed_files=all_failed,
        metrics=metrics,
        ood_summary=ood_summary,
        labels=EXPECTED_CATEGORIES,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "metrics": metrics,
        "ood_summary": ood_summary,
        "failed_files": all_failed,
        "predictions_csv": predictions_csv_path,
        "ood_predictions_csv": ood_csv_path,
        "classification_report": report_path,
        "confusion_matrix_png": cm_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 2 evaluation."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 2): Evaluate introvoyz045/Trash-Net on UCI RealWaste (CPU)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "realwaste",
        help="Path to the extracted UCI RealWaste dataset directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where predictions.csv, classification_report.txt, and confusion_matrix.png are saved.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=DEFAULT_SAMPLES_PER_CLASS,
        help=f"Number of images to sample per closed-set class (default: {DEFAULT_SAMPLES_PER_CLASS}).",
    )
    parser.add_argument(
        "--ood-samples-per-class",
        type=int,
        default=None,
        help="Optional sample limit per unsupported OOD category (default: evaluate all readable OOD images).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed for reproducible balanced sampling (default: {DEFAULT_RANDOM_STATE}).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for Phase 2 evaluation."""
    args = parse_args()
    outputs = run_evaluation(
        dataset_dir=args.dataset_dir,
        results_dir=args.results_dir,
        samples_per_class=args.samples_per_class,
        ood_samples_per_class=args.ood_samples_per_class,
        random_state=args.random_state,
        show_progress=not args.no_progress,
    )
    print(outputs["classification_report"].read_text(encoding="utf-8"))
    print(f"Saved predictions CSV: {outputs['predictions_csv']}")
    print(f"Saved OOD predictions CSV: {outputs['ood_predictions_csv']}")
    print(f"Saved classification report: {outputs['classification_report']}")
    print(f"Saved confusion matrix plot: {outputs['confusion_matrix_png']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
