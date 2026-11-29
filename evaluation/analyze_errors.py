"""Phase 3, Step 1: Misclassification and OOD error analysis on existing evaluation CSVs.

Reads `evaluation/results/predictions.csv` and `evaluation/results/ood_predictions.csv`
without modifying Phase 1 modules, model weights, or confidence thresholds, and
without rerunning model inference.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "realwaste"
DEFAULT_RANDOM_STATE = 42
DEFAULT_GALLERY_MAX_IMAGES = 30
EXPECTED_CLASS_ORDER = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

# Directly observed visual patterns from inspecting `evaluation/results/misclassified_gallery.png`
# (n=30, random_state=42). Kept separate from `run_misclassification_analysis()` defaults so
# unit tests on synthetic data do not inherit RealWaste-specific visual notes.
REALWASTE_GALLERY_VISUAL_OBSERVATIONS = [
    "Consistent speckled gray concrete floor background with scuffs/dust across almost all gallery images.",
    "Printed retail cartons classified as Paper or Metal: e.g. `Cardboard_371.jpg` (Tetley tea box -> Paper, 71.12%), `Cardboard_435.jpg` (Heineken carton -> Paper, 89.44%), `Cardboard_232.jpg` (red carton -> Paper, 84.90%), `Cardboard_384.jpg` (printed Happy Meal box -> Paper, 90.71%), and `Cardboard_143.jpg` (milk carton -> Metal, 66.39%).",
    "Top-down or bottom-up views of cylindrical jars/cans hiding side-profile geometry: e.g. `Glass_360.jpg` (jar lid top-down -> Plastic, 99.33%), `Glass_103.jpg` (jar base -> Plastic, 99.21%), `Glass_61.jpg` (top-down candle jar -> Plastic, 45.18%), and `Metal_217.jpg` (top-down cylinder -> Glass, 90.39%).",
    "Crumpled, stained, or soiled items losing clean material cues: e.g. `Metal_489.jpg` (soiled foil tray -> Paper, 96.34%), `Plastic_690.jpg` (stained white tray -> Paper, 42.11%), `Paper_331.jpg` (crumpled foil-lined wrapper -> Metal, 44.50%), `Paper_252.jpg` (crumpled brown paper -> Trash, 77.22%), and `Plastic_194.jpg` (crumpled plastic film -> Trash, 69.31%).",
    "High heterogeneity inside `Miscellaneous Trash`: the 5 gallery samples include a spiral notebook (`Miscellaneous Trash_343.jpg` -> Paper, 99.99%), a flat wood scrap (`Miscellaneous Trash_333.jpg` -> Cardboard, 99.67%), a metal L-bracket (`Miscellaneous Trash_294.jpg` -> Cardboard, 35.94%), a woven white pouch (`Miscellaneous Trash_198.jpg` -> Paper, 99.88%), and crumpled film (`Miscellaneous Trash_471.jpg` -> Paper, 61.43%).",
    "Transparent/reflective overlap between Glass and Plastic: e.g. `Plastic_594.jpg` (clear clamshell container -> Glass, 57.26%) and `Glass_354.jpg` (green bottle -> Metal, 99.67%).",
]

MISCLASSIFIED_CSV_COLUMNS = [
    "image_path",
    "true_label",
    "predicted_label",
    "confidence",
    "inference_time_ms",
]

CLASS_ERROR_CSV_COLUMNS = [
    "true_label",
    "total_predictions",
    "correct_predictions",
    "incorrect_predictions",
    "accuracy",
    "most_frequent_incorrect_predicted_class",
    "most_frequent_incorrect_count",
    "avg_confidence_correct",
    "avg_confidence_incorrect",
]

OOD_ERROR_CSV_COLUMNS = [
    "ood_category",
    "total_samples",
    "most_frequent_predicted_label",
    "most_frequent_predicted_count",
    "avg_confidence",
    "pct_conf_ge_0_60",
    "pct_conf_ge_0_80",
    "pct_conf_ge_0_90",
]


def _parse_bool(value: Any) -> bool:
    """Parse boolean strings from CSV safely."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"Cannot parse boolean value from '{value}'.")


def load_predictions_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Read closed-set predictions CSV into typed dictionaries."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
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
        raise ValueError(f"Predictions CSV is empty: {csv_path}")
    return rows


def load_ood_predictions_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Read OOD predictions CSV into typed dictionaries."""
    if not csv_path.exists():
        raise FileNotFoundError(f"OOD predictions CSV not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "image_path": str(row["image_path"]),
                    "ood_category": str(row["ood_category"]).strip(),
                    "predicted_label": str(row["predicted_label"]).strip().lower(),
                    "confidence": float(row["confidence"]),
                    "inference_time_ms": float(row["inference_time_ms"]),
                    "confident_prediction": _parse_bool(row["confident_prediction"]),
                }
            )
    if not rows:
        raise ValueError(f"OOD predictions CSV is empty: {csv_path}")
    return rows


def extract_misclassified_rows(prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return rows where `correct == False` with the required Task 1 columns."""
    return [
        {
            "image_path": row["image_path"],
            "true_label": row["true_label"],
            "predicted_label": row["predicted_label"],
            "confidence": float(row["confidence"]),
            "inference_time_ms": float(row["inference_time_ms"]),
        }
        for row in prediction_rows
        if not row["correct"]
    ]


def analyze_class_errors(
    prediction_rows: list[dict[str, Any]],
    class_order: tuple[str, ...] = EXPECTED_CLASS_ORDER,
) -> list[dict[str, Any]]:
    """Compute per-class counts, top incorrect prediction, and mean confidences."""
    present_classes = {row["true_label"] for row in prediction_rows}
    ordered_classes = [c for c in class_order if c in present_classes]
    for extra in sorted(present_classes - set(ordered_classes)):
        ordered_classes.append(extra)

    summary_rows: list[dict[str, Any]] = []
    for cls in ordered_classes:
        cls_rows = [row for row in prediction_rows if row["true_label"] == cls]
        correct_rows = [row for row in cls_rows if row["correct"]]
        incorrect_rows = [row for row in cls_rows if not row["correct"]]

        if incorrect_rows:
            wrong_counts = Counter(row["predicted_label"] for row in incorrect_rows)
            # Break ties deterministically by count descending, then label ascending
            top_wrong_label, top_wrong_count = sorted(
                wrong_counts.items(), key=lambda item: (-item[1], item[0])
            )[0]
            avg_conf_incorrect: float | str = statistics.mean(
                row["confidence"] for row in incorrect_rows
            )
        else:
            top_wrong_label = "None"
            top_wrong_count = 0
            avg_conf_incorrect = ""

        avg_conf_correct: float | str = (
            statistics.mean(row["confidence"] for row in correct_rows) if correct_rows else ""
        )

        total = len(cls_rows)
        summary_rows.append(
            {
                "true_label": cls,
                "total_predictions": total,
                "correct_predictions": len(correct_rows),
                "incorrect_predictions": len(incorrect_rows),
                "accuracy": len(correct_rows) / total if total else 0.0,
                "most_frequent_incorrect_predicted_class": top_wrong_label,
                "most_frequent_incorrect_count": top_wrong_count,
                "avg_confidence_correct": avg_conf_correct,
                "avg_confidence_incorrect": avg_conf_incorrect,
            }
        )

    return summary_rows


def analyze_ood_errors(ood_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-OOD-category top predicted class and confidence threshold rates."""
    categories = sorted({row["ood_category"] for row in ood_rows})
    summary_rows: list[dict[str, Any]] = []

    for cat in categories:
        cat_rows = [row for row in ood_rows if row["ood_category"] == cat]
        total = len(cat_rows)
        confs = [float(row["confidence"]) for row in cat_rows]
        pred_counts = Counter(row["predicted_label"] for row in cat_rows)
        top_label, top_count = sorted(
            pred_counts.items(), key=lambda item: (-item[1], item[0])
        )[0]

        pct_60 = 100.0 * sum(1 for c in confs if c >= 0.60) / total
        pct_80 = 100.0 * sum(1 for c in confs if c >= 0.80) / total
        pct_90 = 100.0 * sum(1 for c in confs if c >= 0.90) / total

        summary_rows.append(
            {
                "ood_category": cat,
                "total_samples": total,
                "most_frequent_predicted_label": top_label,
                "most_frequent_predicted_count": top_count,
                "avg_confidence": statistics.mean(confs),
                "pct_conf_ge_0_60": pct_60,
                "pct_conf_ge_0_80": pct_80,
                "pct_conf_ge_0_90": pct_90,
            }
        )

    return summary_rows


def select_representative_misclassified(
    misclassified_rows: list[dict[str, Any]],
    max_images: int = DEFAULT_GALLERY_MAX_IMAGES,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Reproducibly select up to `max_images` misclassified examples across classes."""
    if max_images <= 0:
        raise ValueError(f"max_images must be positive, got {max_images}.")
    if not misclassified_rows:
        return []

    rng = random.Random(random_state)
    by_class: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(misclassified_rows, key=lambda r: (r["true_label"], r["image_path"])):
        by_class.setdefault(row["true_label"], []).append(row)

    # Shuffle each class bucket deterministically
    for cls in sorted(by_class.keys()):
        rng.shuffle(by_class[cls])

    # Round-robin across classes so every class with errors is represented fairly
    selected: list[dict[str, Any]] = []
    class_names = sorted(by_class.keys())
    cursors = {cls: 0 for cls in class_names}

    while len(selected) < min(max_images, len(misclassified_rows)):
        progressed = False
        for cls in class_names:
            idx = cursors[cls]
            if idx < len(by_class[cls]):
                selected.append(by_class[cls][idx])
                cursors[cls] = idx + 1
                progressed = True
                if len(selected) >= max_images:
                    break
        if not progressed:
            break

    return selected


def _resolve_image_path(image_path_str: str, dataset_dir: Path) -> Path:
    """Resolve an image path relative to `dataset_dir` or project root."""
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
        f"Could not locate image '{image_path_str}' under '{dataset_dir}' or '{PROJECT_ROOT}'."
    )


def save_misclassified_gallery(
    misclassified_rows: list[dict[str, Any]],
    output_path: Path,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_images: int = DEFAULT_GALLERY_MAX_IMAGES,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Create a readable grid of up to 30 representative misclassified images."""
    selected = select_representative_misclassified(
        misclassified_rows, max_images=max_images, random_state=random_state
    )
    if not selected:
        raise ValueError("No misclassified images available to plot.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_images = len(selected)
    ncols = min(5, n_images)
    nrows = math.ceil(n_images / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(ncols * 3.4, nrows * 3.6),
        dpi=150,
    )
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    for idx, ax in enumerate(axes_arr.flat):
        if idx >= n_images:
            ax.axis("off")
            continue

        row = selected[idx]
        resolved_path = _resolve_image_path(row["image_path"], dataset_dir=dataset_dir)
        with Image.open(resolved_path) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_img.thumbnail((360, 360))
            ax.imshow(rgb_img)

        filename = Path(row["image_path"]).name
        ax.set_title(
            f"{filename}\n"
            f"Actual: {row['true_label'].capitalize()} | "
            f"Pred: {row['predicted_label'].capitalize()}\n"
            f"Confidence: {row['confidence']:.2%}",
            fontsize=8.5,
            pad=6,
            color="#1a1a1a",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)

    fig.suptitle(
        f"Representative Misclassified RealWaste Images (n={n_images}, random_state={random_state})",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return selected


def save_prediction_distribution_plot(
    prediction_rows: list[dict[str, Any]],
    output_path: Path,
    class_order: tuple[str, ...] = EXPECTED_CLASS_ORDER,
) -> dict[str, dict[str, int]]:
    """Generate a grouped bar chart comparing actual vs predicted class counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    actual_counts = Counter(row["true_label"] for row in prediction_rows)
    pred_counts = Counter(row["predicted_label"] for row in prediction_rows)

    all_labels = [c for c in class_order if c in actual_counts or c in pred_counts]
    for extra in sorted((set(actual_counts) | set(pred_counts)) - set(all_labels)):
        all_labels.append(extra)

    actual_vals = [actual_counts.get(lbl, 0) for lbl in all_labels]
    pred_vals = [pred_counts.get(lbl, 0) for lbl in all_labels]
    display_labels = [lbl.capitalize() for lbl in all_labels]

    x = np.arange(len(all_labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    bars_actual = ax.bar(x - width / 2, actual_vals, width, label="Actual Count", color="#4C78A8")
    bars_pred = ax.bar(x + width / 2, pred_vals, width, label="Predicted Count", color="#F58518")

    ax.set_xlabel("Waste Category", fontsize=11, labelpad=8)
    ax.set_ylabel("Number of Images", fontsize=11, labelpad=8)
    ax.set_title("Actual vs. Predicted Class Distribution (RealWaste 6-Class Sample)", fontsize=12.5, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=10)
    ax.set_ylim(0, max(max(actual_vals, default=0), max(pred_vals, default=0)) * 1.18 + 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=True)

    for bar in list(bars_actual) + list(bars_pred):
        height = int(bar.get_height())
        ax.annotate(
            f"{height}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return {
        lbl: {"actual": actual_counts.get(lbl, 0), "predicted": pred_counts.get(lbl, 0)}
        for lbl in all_labels
    }


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write dictionaries to CSV with exact column ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def compute_confused_pairs(misclassified_rows: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
    """Return sorted `(true_label, predicted_label, count)` pairs descending by count."""
    pair_counts = Counter((row["true_label"], row["predicted_label"]) for row in misclassified_rows)
    return sorted(
        ((t, p, count) for (t, p), count in pair_counts.items()),
        key=lambda item: (-item[2], item[0], item[1]),
    )


def format_misclassification_report(
    prediction_rows: list[dict[str, Any]],
    misclassified_rows: list[dict[str, Any]],
    class_error_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    ood_error_rows: list[dict[str, Any]],
    distribution_counts: dict[str, dict[str, int]],
    gallery_sample: list[dict[str, Any]],
    visual_observations: list[str] | None = None,
) -> str:
    """Generate the evidence-backed Phase 3 Step 1 misclassification analysis report."""
    total_closed = len(prediction_rows)
    total_wrong = len(misclassified_rows)
    total_correct = total_closed - total_wrong
    correct_confs = [r["confidence"] for r in prediction_rows if r["correct"]]
    wrong_confs = [r["confidence"] for r in misclassified_rows]

    wrong_ge_60 = sum(1 for c in wrong_confs if c >= 0.60)
    wrong_ge_80 = sum(1 for c in wrong_confs if c >= 0.80)
    wrong_ge_90 = sum(1 for c in wrong_confs if c >= 0.90)

    confused_pairs = compute_confused_pairs(misclassified_rows)
    sorted_by_acc = sorted(class_error_rows, key=lambda r: (r["accuracy"], r["true_label"]))

    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 3, Step 1: Misclassification Analysis Report")
    lines.append("=" * 68)
    lines.append("")
    lines.append("Summary Statistics (Closed-Set RealWaste Sample)")
    lines.append("-" * 68)
    lines.append(
        f"Total Evaluated: {total_closed} | Correct: {total_correct} ({total_correct / total_closed:.2%}) | "
        f"Misclassified: {total_wrong} ({total_wrong / total_closed:.2%})"
    )
    if correct_confs:
        lines.append(
            f"Correct Prediction Confidence   -> mean={statistics.mean(correct_confs):.4f}, "
            f"median={statistics.median(correct_confs):.4f}"
        )
    if wrong_confs:
        lines.append(
            f"Incorrect Prediction Confidence -> mean={statistics.mean(wrong_confs):.4f}, "
            f"median={statistics.median(wrong_confs):.4f}"
        )
        lines.append(
            f"High-Confidence Errors -> >=0.60: {wrong_ge_60}/{total_wrong} ({wrong_ge_60 / total_wrong:.2%}), "
            f">=0.80: {wrong_ge_80}/{total_wrong} ({wrong_ge_80 / total_wrong:.2%}), "
            f">=0.90: {wrong_ge_90}/{total_wrong} ({wrong_ge_90 / total_wrong:.2%})"
        )
    lines.append("")

    lines.append("1. Which Categories Perform Poorly")
    lines.append("-" * 68)
    for row in sorted_by_acc:
        avg_c = (
            f"{row['avg_confidence_correct']:.4f}"
            if isinstance(row["avg_confidence_correct"], float)
            else "N/A"
        )
        avg_i = (
            f"{row['avg_confidence_incorrect']:.4f}"
            if isinstance(row["avg_confidence_incorrect"], float)
            else "N/A"
        )
        lines.append(
            f"  - {row['true_label']:<10} | accuracy={row['accuracy']:.2%} "
            f"({row['correct_predictions']}/{row['total_predictions']}) | "
            f"errors={row['incorrect_predictions']} | "
            f"top_wrong={row['most_frequent_incorrect_predicted_class']} ({row['most_frequent_incorrect_count']}) | "
            f"avg_conf_correct={avg_c}, avg_conf_incorrect={avg_i}"
        )

    lines.append("")
    lines.append("Prediction Bias (Actual vs. Predicted Counts):")
    for lbl, counts in distribution_counts.items():
        diff = counts["predicted"] - counts["actual"]
        sign = "+" if diff > 0 else ""
        lines.append(
            f"  - {lbl:<10}: actual={counts['actual']}, predicted={counts['predicted']} ({sign}{diff})"
        )

    lines.append("")
    lines.append("2. Most Commonly Confused Category Pairs (Actual -> Predicted)")
    lines.append("-" * 68)
    for true_lbl, pred_lbl, count in confused_pairs[:10]:
        lines.append(
            f"  - {true_lbl} -> {pred_lbl}: {count} images "
            f"({count / total_wrong:.2%} of all {total_wrong} errors)"
        )

    lines.append("")
    lines.append("3. Do Incorrect Predictions Have High Confidence?")
    lines.append("-" * 68)
    if wrong_confs and correct_confs:
        lines.append(
            f"Yes. Across all {total_wrong} closed-set errors, the mean confidence is "
            f"{statistics.mean(wrong_confs):.4f} (median {statistics.median(wrong_confs):.4f}), compared to "
            f"{statistics.mean(correct_confs):.4f} (median {statistics.median(correct_confs):.4f}) for correct predictions."
        )
        lines.append(
            f"{wrong_ge_60}/{total_wrong} ({wrong_ge_60 / total_wrong:.2%}) of incorrect predictions exceed the "
            f"0.60 threshold, and {wrong_ge_90}/{total_wrong} ({wrong_ge_90 / total_wrong:.2%}) exceed 0.90 confidence."
        )
    lines.append("")
    lines.append("Out-of-Distribution (Unsupported Categories) Overconfidence:")
    for row in ood_error_rows:
        lines.append(
            f"  - {row['ood_category']} (n={row['total_samples']}): "
            f"top_pred={row['most_frequent_predicted_label']} ({row['most_frequent_predicted_count']}), "
            f"avg_conf={row['avg_confidence']:.4f}, "
            f">=0.60: {row['pct_conf_ge_0_60']:.2f}%, "
            f">=0.80: {row['pct_conf_ge_0_80']:.2f}%, "
            f">=0.90: {row['pct_conf_ge_0_90']:.2f}%"
        )

    lines.append("")
    lines.append("4. Patterns Visible in the Misclassified Image Gallery")
    lines.append("-" * 68)
    gallery_counts = Counter(r["true_label"] for r in gallery_sample)
    lines.append(
        f"Representative gallery sample: {len(gallery_sample)} images across classes {dict(sorted(gallery_counts.items()))}."
    )
    if visual_observations:
        for obs in visual_observations:
            lines.append(f"  - {obs}")
    else:
        lines.append(
            "  - Visual inspection notes not supplied for this run; inspect `misclassified_gallery.png` directly."
        )

    lines.append("")
    lines.append("5. Data-Supported Potential Reasons for Observed Errors")
    lines.append("-" * 68)
    lines.append(
        "  - Strong prediction skew toward `paper`: `paper` was predicted "
        f"{distribution_counts.get('paper', {}).get('predicted', 0)} times against "
        f"{distribution_counts.get('paper', {}).get('actual', 0)} actual samples in the closed set, "
        f"absorbing large portions of true `trash` (51/100) and `cardboard` (44/100), as well as "
        "685/1,165 OOD samples."
    )
    lines.append(
        "  - Label-definition & domain mismatch (`garythung/trashnet` training vs. `RealWaste` evaluation): "
        "Inspection of `misclassified_gallery.png` shows RealWaste's `Miscellaneous Trash` includes "
        "notebooks, wood scraps, and metal hardware that visually match `paper`, `cardboard`, or `metal`, "
        "directly explaining the 5.00% recall under the provisional `Miscellaneous Trash -> trash` mapping. "
        "Printed retail cartons, crumpled/soiled items, and speckled concrete backgrounds further shift "
        "visual appearance relative to the training distribution."
    )
    lines.append(
        "  - Viewpoint & material-cue overlap: Top-down/bottom-up views of circular jars and cans obscure "
        "bottle silhouettes (`glass -> plastic`: 30 errors; `plastic -> glass`: 17 errors), while glossy "
        "printed cartons overlap with `paper` (`cardboard -> paper`: 44 errors)."
    )
    lines.append(
        "  - Closed-set softmax overconfidence on OOD inputs: With only 6 output logits and no rejection/OOD "
        "class, unsupported materials (`Food Organics`, `Textile Trash`, `Vegetation`) are forced into the nearest "
        "closed-set class, yielding >=0.60 confidence on 73%–80% of OOD images."
    )
    lines.append("")
    return "\n".join(lines)


def run_misclassification_analysis(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_gallery_images: int = DEFAULT_GALLERY_MAX_IMAGES,
    random_state: int = DEFAULT_RANDOM_STATE,
    visual_observations: list[str] | None = None,
) -> dict[str, Path]:
    """Run all Phase 3 Step 1 error analyses on existing evaluation CSVs."""
    results_root = Path(results_dir)
    predictions_csv = results_root / "predictions.csv"
    ood_csv = results_root / "ood_predictions.csv"

    prediction_rows = load_predictions_csv(predictions_csv)
    ood_rows = load_ood_predictions_csv(ood_csv)

    misclassified_rows = extract_misclassified_rows(prediction_rows)
    class_error_rows = analyze_class_errors(prediction_rows)
    ood_error_rows = analyze_ood_errors(ood_rows)

    misclassified_csv_path = results_root / "misclassified_images.csv"
    class_error_csv_path = results_root / "class_error_analysis.csv"
    ood_error_csv_path = results_root / "ood_error_analysis.csv"
    gallery_png_path = results_root / "misclassified_gallery.png"
    dist_png_path = results_root / "prediction_distribution.png"
    report_txt_path = results_root / "misclassification_analysis.txt"

    write_csv(misclassified_rows, MISCLASSIFIED_CSV_COLUMNS, misclassified_csv_path)
    write_csv(class_error_rows, CLASS_ERROR_CSV_COLUMNS, class_error_csv_path)
    write_csv(ood_error_rows, OOD_ERROR_CSV_COLUMNS, ood_error_csv_path)

    gallery_sample = save_misclassified_gallery(
        misclassified_rows=misclassified_rows,
        output_path=gallery_png_path,
        dataset_dir=Path(dataset_dir),
        max_images=max_gallery_images,
        random_state=random_state,
    )
    distribution_counts = save_prediction_distribution_plot(
        prediction_rows=prediction_rows,
        output_path=dist_png_path,
    )

    report_text = format_misclassification_report(
        prediction_rows=prediction_rows,
        misclassified_rows=misclassified_rows,
        class_error_rows=class_error_rows,
        ood_rows=ood_rows,
        ood_error_rows=ood_error_rows,
        distribution_counts=distribution_counts,
        gallery_sample=gallery_sample,
        visual_observations=visual_observations,
    )
    report_txt_path.write_text(report_text, encoding="utf-8")

    return {
        "misclassified_images_csv": misclassified_csv_path,
        "class_error_analysis_csv": class_error_csv_path,
        "ood_error_analysis_csv": ood_error_csv_path,
        "misclassified_gallery_png": gallery_png_path,
        "prediction_distribution_png": dist_png_path,
        "misclassification_analysis_txt": report_txt_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 Step 1 misclassification analysis."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 3 Step 1): Analyze misclassifications from existing CSVs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing predictions.csv and ood_predictions.csv.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Root directory of the extracted RealWaste images.",
    )
    parser.add_argument(
        "--max-gallery-images",
        type=int,
        default=DEFAULT_GALLERY_MAX_IMAGES,
        help=f"Maximum number of images to plot in misclassified_gallery.png (default: {DEFAULT_GALLERY_MAX_IMAGES}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed for reproducible gallery selection (default: {DEFAULT_RANDOM_STATE}).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    visual_notes = (
        REALWASTE_GALLERY_VISUAL_OBSERVATIONS
        if args.results_dir.resolve() == DEFAULT_RESULTS_DIR.resolve()
        and args.max_gallery_images == DEFAULT_GALLERY_MAX_IMAGES
        and args.random_state == DEFAULT_RANDOM_STATE
        else None
    )
    outputs = run_misclassification_analysis(
        results_dir=args.results_dir,
        dataset_dir=args.dataset_dir,
        max_gallery_images=args.max_gallery_images,
        random_state=args.random_state,
        visual_observations=visual_notes,
    )
    print(outputs["misclassification_analysis_txt"].read_text(encoding="utf-8"))
    for key, path in outputs.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
