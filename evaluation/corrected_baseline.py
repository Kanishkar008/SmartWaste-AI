"""Phase 3, Step 3: Corrected Five-Class Evaluation Baseline (Option B).

Reads existing `evaluation/results/predictions.csv` without modifying Phase 1
modules, weights, thresholds, `predictions.csv`, or `ood_predictions.csv`, and
without rerunning model inference.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
FIVE_MATERIAL_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic")
SIX_MODEL_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

PREDICTIONS_CSV_COLUMNS = [
    "image_path",
    "true_label",
    "predicted_label",
    "confidence",
    "inference_time_ms",
    "correct",
]

FIVE_CLASS_METRICS_COLUMNS = [
    "label",
    "precision",
    "recall",
    "f1_score",
    "support",
    "accuracy",
]

BASELINE_COMPARISON_COLUMNS = [
    "evaluation_version",
    "baseline_role",
    "num_classes",
    "num_evaluated_images",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "scope_note",
]

MISC_DIAGNOSTIC_COLUMNS = [
    "category",
    "total_images",
    "predicted_label_distribution",
    "mean_confidence",
    "median_confidence",
    "count_conf_ge_0_60",
    "pct_conf_ge_0_60",
    "count_conf_ge_0_80",
    "pct_conf_ge_0_80",
    "count_conf_ge_0_90",
    "pct_conf_ge_0_90",
    "note",
]


def _parse_bool(value: Any) -> bool:
    """Parse CSV boolean string safely."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"Cannot parse boolean value from '{value}'.")


def load_predictions(predictions_csv: Path) -> list[dict[str, Any]]:
    """Load existing `predictions.csv` without modifying it."""
    if not predictions_csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_csv}")

    rows: list[dict[str, Any]] = []
    with predictions_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "image_path": str(row["image_path"]),
                    "true_label": str(row["true_label"]).strip().lower(),
                    "predicted_label": str(row["predicted_label"]).strip().lower(),
                    "confidence": float(row["confidence"]),
                    "inference_time_ms": float(row["inference_time_ms"]),
                    "correct": _parse_bool(row["correct"]),
                }
            )
    if not rows:
        raise ValueError(f"Predictions CSV is empty: {predictions_csv}")
    return rows


def split_five_class_and_misc_rows(
    prediction_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exclude `true_label == 'trash'` rows into a separate Miscellaneous Trash list.

    Retains all five material classes (`cardboard`, `glass`, `metal`, `paper`, `plastic`),
    keeping any predictions of `'trash'` on those five classes untouched (`correct=False`).
    """
    five_class_rows: list[dict[str, Any]] = []
    misc_trash_rows: list[dict[str, Any]] = []

    for row in prediction_rows:
        true_lbl = row["true_label"]
        if true_lbl == "trash":
            misc_trash_rows.append(dict(row))
        elif true_lbl in FIVE_MATERIAL_CLASSES:
            item = dict(row)
            # Verify `correct` strictly reflects exact label match (so predicted=='trash' is False)
            item["correct"] = item["predicted_label"] == item["true_label"]
            five_class_rows.append(item)
        else:
            raise ValueError(f"Unexpected true_label '{true_lbl}' in predictions.csv.")

    return five_class_rows, misc_trash_rows


def compute_metrics_for_labels(
    rows: list[dict[str, Any]],
    evaluation_labels: tuple[str, ...],
) -> dict[str, Any]:
    """Compute accuracy, P/R/F1 (per-class, macro, weighted), and confusion matrices."""
    if not rows:
        raise ValueError("Cannot compute metrics on empty rows.")

    y_true = [r["true_label"] for r in rows]
    y_pred = [r["predicted_label"] for r in rows]

    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(evaluation_labels),
        average=None,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(evaluation_labels),
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(evaluation_labels),
        average="weighted",
        zero_division=0,
    )

    cm_eval = confusion_matrix(y_true, y_pred, labels=list(evaluation_labels))
    cm_full = np.zeros((len(evaluation_labels), len(SIX_MODEL_CLASSES)), dtype=int)
    true_idx = {lbl: idx for idx, lbl in enumerate(evaluation_labels)}
    pred_idx = {lbl: idx for idx, lbl in enumerate(SIX_MODEL_CLASSES)}
    for t_lbl, p_lbl in zip(y_true, y_pred):
        if t_lbl in true_idx and p_lbl in pred_idx:
            cm_full[true_idx[t_lbl], pred_idx[p_lbl]] += 1

    sklearn_report = classification_report(
        y_true,
        y_pred,
        labels=list(evaluation_labels),
        digits=4,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, lbl in enumerate(evaluation_labels):
        per_class[lbl] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
            "accuracy": float(recall[idx]),
        }

    pred_counts = Counter(y_pred)
    actual_counts = Counter(y_true)

    return {
        "num_samples": len(rows),
        "num_correct": sum(1 for r in rows if r["predicted_label"] == r["true_label"]),
        "accuracy": acc,
        "per_class": per_class,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": cm_eval,
        "confusion_matrix_with_trash_col": cm_full,
        "sklearn_report": sklearn_report,
        "actual_counts": {lbl: actual_counts.get(lbl, 0) for lbl in evaluation_labels},
        "predicted_counts_all_outputs": {lbl: pred_counts.get(lbl, 0) for lbl in SIX_MODEL_CLASSES},
    }


def build_five_class_metrics_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Build rows for `five_class_metrics.csv`."""
    rows: list[dict[str, Any]] = []
    for lbl in FIVE_MATERIAL_CLASSES:
        stats = metrics["per_class"][lbl]
        rows.append(
            {
                "label": lbl,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1_score"],
                "support": stats["support"],
                "accuracy": stats["accuracy"],
            }
        )

    rows.append(
        {
            "label": "macro_avg",
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1_score": metrics["macro_f1"],
            "support": metrics["num_samples"],
            "accuracy": metrics["accuracy"],
        }
    )
    rows.append(
        {
            "label": "weighted_avg",
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1_score": metrics["weighted_f1"],
            "support": metrics["num_samples"],
            "accuracy": metrics["accuracy"],
        }
    )
    return rows


def build_baseline_comparison_rows(
    six_class_metrics: dict[str, Any],
    five_class_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build rows comparing the historical 6-class and primary 5-class baselines."""
    return [
        {
            "evaluation_version": "Original 6-Class Evaluation",
            "baseline_role": "Historical baseline",
            "num_classes": 6,
            "num_evaluated_images": six_class_metrics["num_samples"],
            "accuracy": six_class_metrics["accuracy"],
            "macro_precision": six_class_metrics["macro_precision"],
            "macro_recall": six_class_metrics["macro_recall"],
            "macro_f1": six_class_metrics["macro_f1"],
            "scope_note": (
                "Includes Miscellaneous Trash mapped provisionally to trash; "
                "not directly equivalent to 5-class material scope."
            ),
        },
        {
            "evaluation_version": "Corrected 5-Class Evaluation",
            "baseline_role": "Primary material-class baseline",
            "num_classes": 5,
            "num_evaluated_images": five_class_metrics["num_samples"],
            "accuracy": five_class_metrics["accuracy"],
            "macro_precision": five_class_metrics["macro_precision"],
            "macro_recall": five_class_metrics["macro_recall"],
            "macro_f1": five_class_metrics["macro_f1"],
            "scope_note": (
                "Evaluates 5 material categories (cardboard, glass, metal, paper, plastic); "
                "Miscellaneous Trash excluded from closed-set accuracy and analyzed separately."
            ),
        },
    ]


def analyze_miscellaneous_trash_diagnostic(
    misc_trash_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate separate diagnostic metrics for the 100 Miscellaneous Trash images."""
    if not misc_trash_rows:
        raise ValueError("No Miscellaneous Trash rows available for diagnostic analysis.")

    total = len(misc_trash_rows)
    confs = [float(r["confidence"]) for r in misc_trash_rows]
    pred_counts = Counter(r["predicted_label"] for r in misc_trash_rows)
    ordered_dist = {
        lbl: count
        for lbl, count in sorted(pred_counts.items(), key=lambda item: (-item[1], item[0]))
    }

    c60 = sum(1 for c in confs if c >= 0.60)
    c80 = sum(1 for c in confs if c >= 0.80)
    c90 = sum(1 for c in confs if c >= 0.90)

    return {
        "category": "Miscellaneous Trash",
        "total_images": total,
        "predicted_label_distribution": ordered_dist,
        "mean_confidence": float(statistics.mean(confs)),
        "median_confidence": float(statistics.median(confs)),
        "count_conf_ge_0_60": c60,
        "pct_conf_ge_0_60": 100.0 * c60 / total,
        "count_conf_ge_0_80": c80,
        "pct_conf_ge_0_80": 100.0 * c80 / total,
        "count_conf_ge_0_90": c90,
        "pct_conf_ge_0_90": 100.0 * c90 / total,
        "note": (
            "Separate residual-category diagnostic only; NOT a standard OOD accuracy measurement "
            "because reliable per-image material ground truth has not been established."
        ),
    }


def save_five_class_confusion_matrix_plot(
    cm_with_trash_col: np.ndarray,
    output_path: Path,
    accuracy: float,
) -> None:
    """Render the 5-class confusion matrix (showing off-target `trash` predictions in col 6)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_labels = [lbl.capitalize() for lbl in FIVE_MATERIAL_CLASSES]
    x_labels = [lbl.capitalize() for lbl in FIVE_MATERIAL_CLASSES] + ["Trash\n(6th output)"]

    row_sums = cm_with_trash_col.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_with_trash_col.astype(float),
        row_sums,
        out=np.zeros_like(cm_with_trash_col, dtype=float),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=150)
    im = ax.imshow(cm_with_trash_col, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Image Count", rotation=270, labelpad=15)

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels, rotation=25, ha="right")
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Predicted Model Output", fontsize=11, labelpad=8)
    ax.set_ylabel("True Material Label", fontsize=11, labelpad=8)
    ax.set_title(
        "SmartWaste AI - Corrected 5-Class Material Baseline Confusion Matrix\n"
        f"Accuracy: {accuracy * 100:.2f}% (Trash predictions counted as errors)",
        fontsize=12,
        pad=12,
    )

    # Subtle vertical divider separating the 5 evaluated columns from the 6th off-target trash output
    ax.axvline(4.5, color="#444444", linestyle="--", linewidth=1.2)

    thresh = cm_with_trash_col.max() / 2.0 if cm_with_trash_col.size > 0 else 0.0
    for i in range(cm_with_trash_col.shape[0]):
        for j in range(cm_with_trash_col.shape[1]):
            count = int(cm_with_trash_col[i, j])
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


def format_five_class_classification_report(five_metrics: dict[str, Any]) -> str:
    """Format `five_class_classification_report.txt`."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 3, Step 3: Corrected 5-Class Material Classification Report")
    lines.append("=" * 76)
    lines.append("")
    lines.append(
        "Evaluation Labels (5 Material Classes): " + ", ".join(FIVE_MATERIAL_CLASSES)
    )
    lines.append(
        "Note: Predictions of `trash` on these five classes are preserved as incorrect predictions "
        "(the underlying model still has 6 output logits)."
    )
    lines.append("")
    lines.append(
        f"Overall Accuracy: {five_metrics['accuracy']:.4f} ({five_metrics['accuracy'] * 100:.2f}%) "
        f"[{five_metrics['num_correct']}/{five_metrics['num_samples']}]"
    )
    lines.append(
        f"Macro Avg    -> Precision: {five_metrics['macro_precision']:.4f}, "
        f"Recall: {five_metrics['macro_recall']:.4f}, "
        f"F1-score: {five_metrics['macro_f1']:.4f}"
    )
    lines.append(
        f"Weighted Avg -> Precision: {five_metrics['weighted_precision']:.4f}, "
        f"Recall: {five_metrics['weighted_recall']:.4f}, "
        f"F1-score: {five_metrics['weighted_f1']:.4f}"
    )
    lines.append("")
    lines.append("Per-Class Metrics (5 Evaluation Labels):")
    lines.append(five_metrics["sklearn_report"].rstrip())
    lines.append("")

    lines.append("5x5 Confusion Matrix (Evaluation Labels Only; rows=true, cols=predicted):")
    col_w = 11
    lines.append(" " * 12 + "".join(lbl.rjust(col_w) for lbl in FIVE_MATERIAL_CLASSES))
    cm5 = five_metrics["confusion_matrix"]
    for idx, lbl in enumerate(FIVE_MATERIAL_CLASSES):
        lines.append(lbl.ljust(12) + "".join(str(int(v)).rjust(col_w) for v in cm5[idx]))

    lines.append("")
    lines.append("Full 5x6 Confusion Matrix (Including Off-Target `trash` Predictions in Col 6):")
    lines.append(" " * 12 + "".join(lbl.rjust(col_w) for lbl in SIX_MODEL_CLASSES))
    cm6 = five_metrics["confusion_matrix_with_trash_col"]
    for idx, lbl in enumerate(FIVE_MATERIAL_CLASSES):
        lines.append(lbl.ljust(12) + "".join(str(int(v)).rjust(col_w) for v in cm6[idx]))

    lines.append("")
    return "\n".join(lines)


def format_corrected_baseline_report(
    six_metrics: dict[str, Any],
    five_metrics: dict[str, Any],
    misc_diag: dict[str, Any],
) -> str:
    """Format `corrected_baseline_report.txt` addressing all 7 Task 5 questions."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 3, Step 3: Corrected Baseline Report (Option B)")
    lines.append("=" * 76)
    lines.append("")

    lines.append("1. Why the Five-Class Benchmark Is the Primary Evaluation")
    lines.append("-" * 76)
    lines.append(
        "The Phase 3 Step 2 label mapping audit established that RealWaste's `Cardboard`, `Glass`, "
        "`Metal`, `Paper`, and `Plastic` categories map cleanly to Trash-Net's five material classes "
        "(with limited boundary overlap such as printed retail cartons or clear containers). Evaluating "
        "these five material classes measures genuine material-classification capability on the 500 "
        "balanced material samples (100 per class) without taxonomy-induced distortion."
    )
    lines.append("")

    lines.append("2. Why `Miscellaneous Trash` Is Analyzed Separately")
    lines.append("-" * 76)
    lines.append(
        "Both RealWaste documentation and visual audit of all 100 sampled images confirm that "
        "`Miscellaneous Trash` is a heterogeneous residual landfill category (mixing sponges, ceramics, "
        "electronics, hair/lint, backpacks, books, wood scraps, and metal hardware) rather than a uniform "
        "`trash` material class. Treating it as a single closed-set label penalized valid material "
        "identifications (e.g., paper books) and mixed taxonomy mismatch with classification error. "
        "It is therefore excluded from closed-set material accuracy and reported as a separate diagnostic "
        "(not a standard OOD accuracy metric, because per-image material ground truth is not established). "
        "The existing 1,165 OOD predictions (`Food Organics`, `Textile Trash`, `Vegetation`) remain unchanged."
    )
    lines.append("")

    lines.append("3. Original Six-Class Results (Historical Baseline)")
    lines.append("-" * 76)
    lines.append(
        f"Evaluated Images: {six_metrics['num_samples']} (6 classes x 100) | "
        f"Accuracy: {six_metrics['accuracy']:.4f} ({six_metrics['accuracy'] * 100:.2f}%)"
    )
    lines.append(
        f"Macro Avg -> Precision: {six_metrics['macro_precision']:.4f}, "
        f"Recall: {six_metrics['macro_recall']:.4f}, "
        f"F1-score: {six_metrics['macro_f1']:.4f}"
    )
    lines.append("")

    lines.append("4. Corrected Five-Class Results (Primary Material-Class Baseline)")
    lines.append("-" * 76)
    lines.append(
        "Note: Because the category scopes differ (5 material classes / 500 images vs. 6 classes / 600 images), "
        "the two evaluations are NOT directly equivalent; the 6-class run is retained only as a historical baseline."
    )
    lines.append(
        f"Evaluated Images: {five_metrics['num_samples']} (5 classes x 100) | "
        f"Accuracy: {five_metrics['accuracy']:.4f} ({five_metrics['accuracy'] * 100:.2f}%) "
        f"[{five_metrics['num_correct']}/{five_metrics['num_samples']}]"
    )
    lines.append(
        f"Macro Avg    -> Precision: {five_metrics['macro_precision']:.4f}, "
        f"Recall: {five_metrics['macro_recall']:.4f}, "
        f"F1-score: {five_metrics['macro_f1']:.4f}"
    )
    lines.append(
        f"Weighted Avg -> Precision: {five_metrics['weighted_precision']:.4f}, "
        f"Recall: {five_metrics['weighted_recall']:.4f}, "
        f"F1-score: {five_metrics['weighted_f1']:.4f}"
    )
    lines.append("")
    lines.append("Per-Class Breakdown (5 Material Classes):")
    for lbl in FIVE_MATERIAL_CLASSES:
        s = five_metrics["per_class"][lbl]
        lines.append(
            f"  - {lbl:<10}: P={s['precision']:.4f}, R={s['recall']:.4f}, "
            f"F1={s['f1_score']:.4f}, support={s['support']}"
        )
    lines.append("")
    lines.append("Separate `Miscellaneous Trash` Diagnostic (n=100, NOT standard OOD accuracy):")
    lines.append(f"  - Predicted Label Distribution: {misc_diag['predicted_label_distribution']}")
    lines.append(
        f"  - Confidence: mean={misc_diag['mean_confidence']:.4f}, "
        f"median={misc_diag['median_confidence']:.4f}"
    )
    lines.append(
        f"  - Confidence Thresholds -> >=0.60: {misc_diag['count_conf_ge_0_60']}/100 ({misc_diag['pct_conf_ge_0_60']:.2f}%), "
        f">=0.80: {misc_diag['count_conf_ge_0_80']}/100 ({misc_diag['pct_conf_ge_0_80']:.2f}%), "
        f">=0.90: {misc_diag['count_conf_ge_0_90']}/100 ({misc_diag['pct_conf_ge_0_90']:.2f}%)"
    )
    lines.append("")

    lines.append("5. Which Material Categories Remain Difficult")
    lines.append("-" * 76)
    cb = five_metrics["per_class"]["cardboard"]
    pl = five_metrics["per_class"]["plastic"]
    gl = five_metrics["per_class"]["glass"]
    pp = five_metrics["per_class"]["paper"]
    mt = five_metrics["per_class"]["metal"]
    cm6 = five_metrics["confusion_matrix_with_trash_col"]
    lines.append(
        f"  - `cardboard` (recall {cb['recall']:.4f}, precision {cb['precision']:.4f}, F1 {cb['f1_score']:.4f}): "
        f"{int(cm6[0, 3])}/{cb['support']} samples misclassified as `paper` and "
        f"{int(cm6[0, 2])}/{cb['support']} as `metal`."
    )
    lines.append(
        f"  - `plastic` (recall {pl['recall']:.4f}, precision {pl['precision']:.4f}, F1 {pl['f1_score']:.4f}): "
        f"errors spread across `glass` ({int(cm6[4, 1])}/{pl['support']}), `metal` ({int(cm6[4, 2])}/{pl['support']}), "
        f"`paper` ({int(cm6[4, 3])}/{pl['support']}), `cardboard` ({int(cm6[4, 0])}/{pl['support']}), "
        f"and `trash` ({int(cm6[4, 5])}/{pl['support']})."
    )
    lines.append(
        f"  - `glass` (recall {gl['recall']:.4f}, precision {gl['precision']:.4f}, F1 {gl['f1_score']:.4f}): "
        f"{int(cm6[1, 4])}/{gl['support']} samples misclassified as `plastic` and "
        f"{int(cm6[1, 2])}/{gl['support']} as `metal`."
    )
    lines.append(
        f"  - `paper` shows higher recall ({pp['recall']:.4f}) but low precision ({pp['precision']:.4f}, "
        f"F1 {pp['f1_score']:.4f}) due to false positives from `cardboard` ({int(cm6[0, 3])}) "
        f"and `plastic` ({int(cm6[4, 3])}), plus {int(cm6[3, 5])}/{pp['support']} true `paper` images predicted as `trash`."
    )
    lines.append(
        f"  - `metal` remains the strongest material class (recall {mt['recall']:.4f}, "
        f"precision {mt['precision']:.4f}, F1 {mt['f1_score']:.4f})."
    )
    lines.append("")

    lines.append("6. Does Prediction Skew Toward `paper` and `metal` Persist?")
    lines.append("-" * 76)
    pred_5 = five_metrics["predicted_counts_all_outputs"]
    lines.append(
        "Yes. Even after excluding all 100 `Miscellaneous Trash` rows, the 500 remaining material images "
        "(100 actual per class) still exhibit strong skew toward `paper` and `metal`:"
    )
    for lbl in SIX_MODEL_CLASSES:
        actual = five_metrics["actual_counts"].get(lbl, 0)
        predicted = pred_5.get(lbl, 0)
        lines.append(f"  - {lbl:<10}: actual={actual}, predicted={predicted}")
    lines.append(
        "Additionally, `trash` was predicted 25 times across the 500 material images (16 from `paper`, "
        "7 from `plastic`, 1 from `cardboard`, 1 from `metal`), all counted as errors."
    )
    lines.append("")

    lines.append("7. Limitations of This Evaluation")
    lines.append("-" * 76)
    lines.append(
        "  - `Miscellaneous Trash` (100 images) is excluded rather than manually re-annotated into material "
        "subclasses, so recoverable single-material items inside that folder are not scored."
    )
    lines.append(
        "  - The 5-class sample consists of 100 images per class (500 total) from a single waste facility "
        "(Whyte's Gully) rather than the full 3,092 images across those 5 RealWaste folders."
    )
    lines.append(
        "  - The pretrained model retains a 6-class linear head (`introvoyz045/Trash-Net`), so predictions "
        "can still fall into the 6th `trash` logit (25/500 images) without fine-tuning or head modification."
    )
    lines.append(
        "  - Evaluation covers offline CPU predictions only; no threshold tuning or OOD calibration was applied."
    )
    lines.append("")
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write rows to CSV preserving exact column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def run_corrected_baseline(
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Execute Phase 3 Step 3 Option B evaluation using existing `predictions.csv`."""
    results_root = Path(results_dir)
    predictions_csv = results_root / "predictions.csv"

    all_rows = load_predictions(predictions_csv)
    five_class_rows, misc_trash_rows = split_five_class_and_misc_rows(all_rows)

    six_metrics = compute_metrics_for_labels(all_rows, evaluation_labels=SIX_MODEL_CLASSES)
    five_metrics = compute_metrics_for_labels(five_class_rows, evaluation_labels=FIVE_MATERIAL_CLASSES)
    misc_diag = analyze_miscellaneous_trash_diagnostic(misc_trash_rows)

    # Task 1: five_class_predictions.csv
    five_pred_csv_path = results_root / "five_class_predictions.csv"
    write_csv(five_class_rows, PREDICTIONS_CSV_COLUMNS, five_pred_csv_path)

    # Task 2: five_class_metrics.csv, five_class_classification_report.txt, five_class_confusion_matrix.png
    five_metrics_csv_path = results_root / "five_class_metrics.csv"
    write_csv(build_five_class_metrics_rows(five_metrics), FIVE_CLASS_METRICS_COLUMNS, five_metrics_csv_path)

    five_report_path = results_root / "five_class_classification_report.txt"
    five_report_path.write_text(
        format_five_class_classification_report(five_metrics),
        encoding="utf-8",
    )

    five_cm_png_path = results_root / "five_class_confusion_matrix.png"
    save_five_class_confusion_matrix_plot(
        cm_with_trash_col=five_metrics["confusion_matrix_with_trash_col"],
        output_path=five_cm_png_path,
        accuracy=five_metrics["accuracy"],
    )

    # Task 3: baseline_comparison.csv
    comparison_csv_path = results_root / "baseline_comparison.csv"
    write_csv(
        build_baseline_comparison_rows(six_metrics, five_metrics),
        BASELINE_COMPARISON_COLUMNS,
        comparison_csv_path,
    )

    # Task 4: miscellaneous_trash_diagnostic.csv
    misc_diag_csv_path = results_root / "miscellaneous_trash_diagnostic.csv"
    write_csv([misc_diag], MISC_DIAGNOSTIC_COLUMNS, misc_diag_csv_path)

    # Task 5: corrected_baseline_report.txt
    corrected_report_path = results_root / "corrected_baseline_report.txt"
    corrected_report_path.write_text(
        format_corrected_baseline_report(six_metrics, five_metrics, misc_diag),
        encoding="utf-8",
    )

    return {
        "six_class_metrics": six_metrics,
        "five_class_metrics": five_metrics,
        "misc_diagnostic": misc_diag,
        "artifacts": {
            "five_class_predictions_csv": five_pred_csv_path,
            "five_class_metrics_csv": five_metrics_csv_path,
            "five_class_classification_report_txt": five_report_path,
            "five_class_confusion_matrix_png": five_cm_png_path,
            "baseline_comparison_csv": comparison_csv_path,
            "miscellaneous_trash_diagnostic_csv": misc_diag_csv_path,
            "corrected_baseline_report_txt": corrected_report_path,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 3 Step 3): Corrected 5-class evaluation baseline."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing existing `predictions.csv` and `ood_predictions.csv`.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_corrected_baseline(results_dir=args.results_dir)
    print(result["artifacts"]["corrected_baseline_report_txt"].read_text(encoding="utf-8"))
    for name, path in result["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
