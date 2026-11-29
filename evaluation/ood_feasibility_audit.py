"""Phase 5, Step 1: OOD Detection Feasibility Audit for the Trained 5-Class Model.

Evaluates the frozen SigLIP backbone + trained `best_five_class_head.pt` on the
1,165 unsupported RealWaste OOD images (`Food Organics`, `Textile Trash`,
`Vegetation`) listed in `evaluation/results/ood_predictions.csv`, compares OOD
behavior against known 5-class validation predictions (`validation_features.pt`),
evaluates candidate OOD detection scores (MSP, Entropy, Cosine & Mahalanobis
feature distances from `train_features.pt`, and Energy score), and creates a
reproducible stratified OOD calibration / OOD evaluation split.

Does NOT modify checkpoints, retrain weights, implement a rejection threshold,
or access the 500 held-out test images.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from evaluation.final_test_evaluation import compute_file_sha256, verify_and_load_checkpoint
from model import load_model
from training.classifier_head import EXPECTED_INPUT_DIM, FIVE_CLASS_ID2LABEL
from training.extract_features import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    configure_cpu_threads,
    extract_mean_pooled_batch,
    load_manifest_records,
    load_test_exclusion_paths,
    prepare_frozen_vision_backbone,
)
from training.train_head import load_cached_split
from utils.preprocessing import load_rgb_image

DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "training" / "outputs" / "five_class_head" / "best_five_class_head.pt"
)
DEFAULT_OOD_CSV = PROJECT_ROOT / "evaluation" / "results" / "ood_predictions.csv"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "realwaste"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "ood_detection"

EXPECTED_OOD_COUNTS = {
    "Food Organics": 411,
    "Textile Trash": 318,
    "Vegetation": 436,
}
DEFAULT_BATCH_SIZE = 2
DEFAULT_NUM_THREADS = 4
DEFAULT_RANDOM_STATE = 42
DEFAULT_CALIBRATION_FRACTION = 0.50

OOD_PREDICTIONS_COLUMNS = [
    "image_path",
    "true_ood_category",
    "predicted_material",
    "maximum_softmax_confidence",
    "entropy",
    "energy_score",
    "min_cosine_distance",
    "min_mahalanobis_distance",
    "inference_time_ms",
]

CONFIDENCE_SUMMARY_COLUMNS = [
    "dataset_group",
    "count",
    "mean_confidence",
    "median_confidence",
    "p10_confidence",
    "p25_confidence",
    "p75_confidence",
    "p90_confidence",
    "mean_entropy",
    "median_entropy",
    "pct_conf_ge_0_60",
    "pct_conf_ge_0_80",
    "pct_conf_ge_0_90",
    "predicted_distribution",
]

CANDIDATE_METHOD_COLUMNS = [
    "method_name",
    "score_direction",
    "calibration_auroc",
    "calibration_aupr",
    "fpr_at_95_id_tpr",
    "val_id_mean_score",
    "ood_cal_mean_score",
    "notes",
]

SPLIT_MANIFEST_COLUMNS = [
    "image_path",
    "true_ood_category",
    "ood_partition",
]


def _resolve_ood_image_path(image_path_str: str, dataset_dir: Path) -> Path:
    """Resolve an OOD image path relative to `dataset_dir` or project root."""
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
        f"OOD image '{image_path_str}' not found under '{dataset_dir}' or '{PROJECT_ROOT}'."
    )


def load_and_verify_ood_manifest(
    ood_csv_path: Path,
    dataset_dir: Path,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    test_csv: Path | None = DEFAULT_TEST_CSV,
    expected_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Verify OOD image availability, counts, uniqueness, and non-overlap with ID splits."""
    if not ood_csv_path.exists():
        raise FileNotFoundError(f"OOD CSV not found: {ood_csv_path}")

    with ood_csv_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError(f"OOD CSV is empty: {ood_csv_path}")

    # Collect ID path sets (only path strings; never loads ID/test images)
    forbidden_abs: set[str] = set()
    if train_manifest and Path(train_manifest).exists():
        forbidden_abs |= {r["absolute_path"] for r in load_manifest_records(Path(train_manifest), "train")}
    if val_manifest and Path(val_manifest).exists():
        forbidden_abs |= {r["absolute_path"] for r in load_manifest_records(Path(val_manifest), "validation")}
    if test_csv and Path(test_csv).exists():
        forbidden_abs |= load_test_exclusion_paths(Path(test_csv))

    seen_abs: set[str] = set()
    verified_items: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for row in raw_rows:
        cat = str(row["ood_category"]).strip()
        rel_path = str(row["image_path"])
        resolved = _resolve_ood_image_path(rel_path, dataset_dir=dataset_dir)
        norm_abs = os.path.normcase(str(resolved.resolve()))
        if norm_abs in seen_abs:
            raise ValueError(f"Duplicate OOD image path detected: {resolved}")
        if norm_abs in forbidden_abs:
            raise ValueError(f"OOD image '{resolved}' overlaps with train/val/test set!")
        seen_abs.add(norm_abs)
        counts[cat] += 1
        verified_items.append(
            {
                "image_path": rel_path,
                "resolved_path": resolved,
                "true_ood_category": cat,
            }
        )

    if expected_counts is not None and dict(counts) != expected_counts:
        raise ValueError(
            f"OOD category counts {dict(counts)} do not match expected {expected_counts}."
        )

    return verified_items


def fit_training_feature_reference(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    num_classes: int = len(FIVE_CLASS_ID2LABEL),
    cov_reg: float = 1e-4,
) -> dict[str, Any]:
    """Fit class centroids, normalized centroids, and regularized precision matrix on train features."""
    feats = train_features.to(torch.float64)
    labels = train_labels.to(torch.long)

    centroids = []
    centered_parts = []
    for cls_id in range(num_classes):
        mask = labels == cls_id
        cls_feats = feats[mask]
        if cls_feats.shape[0] == 0:
            raise ValueError(f"Training features missing class_id={cls_id}.")
        mu = cls_feats.mean(dim=0)
        centroids.append(mu)
        centered_parts.append(cls_feats - mu.unsqueeze(0))

    centroid_mat = torch.stack(centroids, dim=0)  # (5, 768)
    centroid_norms = torch.nn.functional.normalize(centroid_mat, p=2, dim=-1)

    centered_all = torch.cat(centered_parts, dim=0)
    cov = (centered_all.T @ centered_all) / max(centered_all.shape[0] - 1, 1)
    cov_reg_mat = cov + cov_reg * torch.eye(feats.shape[1], dtype=torch.float64)
    precision_mat = torch.linalg.pinv(cov_reg_mat)

    return {
        "centroids": centroid_mat.to(torch.float32),
        "normalized_centroids": centroid_norms.to(torch.float32),
        "precision_matrix": precision_mat.to(torch.float32),
    }


def score_features_and_logits(
    features: torch.Tensor,
    logits: torch.Tensor,
    feature_ref: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute MSP, Shannon entropy, Energy score, and Cosine/Mahalanobis distances."""
    probs = torch.softmax(logits, dim=-1)
    max_conf, pred_ids = probs.max(dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    energy = -torch.logsumexp(logits, dim=-1)

    # Cosine distance to nearest training class centroid: 1 - max_c cos(z, mu_c)
    norm_feats = torch.nn.functional.normalize(features, p=2, dim=-1)
    cos_sims = norm_feats @ feature_ref["normalized_centroids"].T  # (B, 5)
    min_cos_dist = 1.0 - cos_sims.max(dim=-1).values

    # Mahalanobis distance to nearest training class mean: sqrt(min_c (z-mu)^T Sigma^-1 (z-mu))
    centroids = feature_ref["centroids"]  # (5, 768)
    prec = feature_ref["precision_matrix"]  # (768, 768)
    mahal_dists = []
    for cls_id in range(centroids.shape[0]):
        diff = features - centroids[cls_id].unsqueeze(0)  # (B, 768)
        sq_dist = ((diff @ prec) * diff).sum(dim=-1).clamp_min(0.0)
        mahal_dists.append(torch.sqrt(sq_dist))
    min_mahal_dist = torch.stack(mahal_dists, dim=-1).min(dim=-1).values

    return {
        "pred_ids": pred_ids.cpu().numpy(),
        "max_conf": max_conf.cpu().numpy(),
        "entropy": entropy.cpu().numpy(),
        "energy": energy.cpu().numpy(),
        "min_cos_dist": min_cos_dist.cpu().numpy(),
        "min_mahal_dist": min_mahal_dist.cpu().numpy(),
    }


def run_ood_inference(
    ood_items: list[dict[str, Any]],
    vision_model: Any,
    processor: Any,
    head: Any,
    feature_ref: dict[str, Any],
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Incrementally extract frozen backbone features and score OOD images on CPU."""
    head.eval()
    vision_model.eval()
    rows: list[dict[str, Any]] = []

    indices = list(range(0, len(ood_items), batch_size))
    iterator = (
        tqdm(indices, desc="Scoring OOD images (CPU)", unit="batch")
        if show_progress
        else indices
    )

    for start in iterator:
        batch = ood_items[start : start + batch_size]
        pil_images = []
        try:
            for item in batch:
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
            scored = score_features_and_logits(features, logits, feature_ref)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_image_ms = batch_ms / len(batch)

        for idx, item in enumerate(batch):
            pred_label = FIVE_CLASS_ID2LABEL[int(scored["pred_ids"][idx])]
            rows.append(
                {
                    "image_path": item["image_path"],
                    "true_ood_category": item["true_ood_category"],
                    "predicted_material": pred_label,
                    "maximum_softmax_confidence": float(scored["max_conf"][idx]),
                    "entropy": float(scored["entropy"][idx]),
                    "energy_score": float(scored["energy"][idx]),
                    "min_cosine_distance": float(scored["min_cos_dist"][idx]),
                    "min_mahalanobis_distance": float(scored["min_mahal_dist"][idx]),
                    "inference_time_ms": float(per_image_ms),
                }
            )

        del encoded, pixel_values, features, logits
        gc.collect()

    return rows


def score_validation_id_split(
    val_features: torch.Tensor,
    head: Any,
    feature_ref: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Score cached 5-class validation features using the same trained head and reference."""
    head.eval()
    with torch.inference_mode():
        logits = head(val_features.to(torch.float32))
        return score_features_and_logits(val_features.to(torch.float32), logits, feature_ref)


def _summarize_group_scores(
    group_name: str,
    confs: np.ndarray,
    entropies: np.ndarray,
    pred_labels: list[str],
) -> dict[str, Any]:
    """Compute confidence quantiles, entropy stats, threshold rates, and predicted mix."""
    n = len(confs)
    pred_counts = dict(Counter(pred_labels).most_common())
    return {
        "dataset_group": group_name,
        "count": n,
        "mean_confidence": float(np.mean(confs)),
        "median_confidence": float(np.median(confs)),
        "p10_confidence": float(np.percentile(confs, 10)),
        "p25_confidence": float(np.percentile(confs, 25)),
        "p75_confidence": float(np.percentile(confs, 75)),
        "p90_confidence": float(np.percentile(confs, 90)),
        "mean_entropy": float(np.mean(entropies)),
        "median_entropy": float(np.median(entropies)),
        "pct_conf_ge_0_60": float(100.0 * np.mean(confs >= 0.60)),
        "pct_conf_ge_0_80": float(100.0 * np.mean(confs >= 0.80)),
        "pct_conf_ge_0_90": float(100.0 * np.mean(confs >= 0.90)),
        "predicted_distribution": pred_counts,
    }


def build_confidence_summary_rows(
    val_scored: dict[str, np.ndarray],
    ood_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build confidence and entropy summary comparing Validation ID against each OOD category."""
    val_preds = [FIVE_CLASS_ID2LABEL[int(pid)] for pid in val_scored["pred_ids"]]
    summary_rows = [
        _summarize_group_scores(
            "Validation_ID (5-Class)",
            val_scored["max_conf"],
            val_scored["entropy"],
            val_preds,
        )
    ]

    for cat in sorted({r["true_ood_category"] for r in ood_rows}):
        cat_rows = [r for r in ood_rows if r["true_ood_category"] == cat]
        summary_rows.append(
            _summarize_group_scores(
                cat,
                np.array([r["maximum_softmax_confidence"] for r in cat_rows], dtype=float),
                np.array([r["entropy"] for r in cat_rows], dtype=float),
                [r["predicted_material"] for r in cat_rows],
            )
        )

    summary_rows.append(
        _summarize_group_scores(
            "All_OOD_Combined",
            np.array([r["maximum_softmax_confidence"] for r in ood_rows], dtype=float),
            np.array([r["entropy"] for r in ood_rows], dtype=float),
            [r["predicted_material"] for r in ood_rows],
        )
    )
    return summary_rows


def create_stratified_ood_split(
    ood_rows: list[dict[str, Any]],
    calibration_fraction: float = DEFAULT_CALIBRATION_FRACTION,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create reproducible stratified OOD calibration and untouched OOD evaluation splits."""
    ordered_rows = sorted(ood_rows, key=lambda r: (r["true_ood_category"], r["image_path"]))
    indices = list(range(len(ordered_rows)))
    strata = [r["true_ood_category"] for r in ordered_rows]

    cal_idx, eval_idx = train_test_split(
        indices,
        train_size=calibration_fraction,
        stratify=strata,
        random_state=random_state,
    )

    cal_rows = [ordered_rows[i] for i in sorted(cal_idx)]
    eval_rows = [ordered_rows[i] for i in sorted(eval_idx)]
    return cal_rows, eval_rows


def _fpr_at_95_id_tpr(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute OOD false-positive rate (OOD accepted as ID) when 95% of ID is accepted.

    Assumes higher score means MORE likely OOD.
    """
    # Threshold at 95th percentile of ID scores so >=95% of ID falls below threshold
    tau = float(np.percentile(id_scores, 95.0))
    return float(np.mean(ood_scores <= tau))


def evaluate_candidate_methods_on_calibration(
    val_scored: dict[str, np.ndarray],
    ood_cal_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare candidate OOD detectors strictly on Validation ID vs. OOD Calibration split."""
    n_id = len(val_scored["max_conf"])
    n_ood = len(ood_cal_rows)
    y_true_ood = np.concatenate([np.zeros(n_id, dtype=int), np.ones(n_ood, dtype=int)])

    methods = [
        (
            "Maximum Softmax Probability (1 - MSP)",
            "Higher = more OOD (lower max confidence)",
            1.0 - val_scored["max_conf"],
            1.0 - np.array([r["maximum_softmax_confidence"] for r in ood_cal_rows], dtype=float),
            "Baseline confidence-only score",
        ),
        (
            "Predictive Entropy",
            "Higher = more OOD (higher uncertainty)",
            val_scored["entropy"],
            np.array([r["entropy"] for r in ood_cal_rows], dtype=float),
            "Full 5-class softmax dispersion (max ln(5)=1.6094)",
        ),
        (
            "Energy Score (-LogSumExp)",
            "Higher = more OOD (weaker unnormalized logits)",
            val_scored["energy"],
            np.array([r["energy_score"] for r in ood_cal_rows], dtype=float),
            "Temperature T=1.0 logit energy",
        ),
        (
            "Cosine Feature Distance (Train Centroids)",
            "Higher = more OOD (farther from nearest train centroid)",
            val_scored["min_cos_dist"],
            np.array([r["min_cosine_distance"] for r in ood_cal_rows], dtype=float),
            "768-D frozen SigLIP cosine distance to 5 train centroids",
        ),
        (
            "Mahalanobis Feature Distance (Train Features)",
            "Higher = more OOD (farther from nearest train Gaussian)",
            val_scored["min_mahal_dist"],
            np.array([r["min_mahalanobis_distance"] for r in ood_cal_rows], dtype=float),
            "768-D frozen SigLIP regularized Mahalanobis distance",
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, direction, id_scores, ood_scores, note in methods:
        combined = np.concatenate([id_scores, ood_scores])
        auroc = float(roc_auc_score(y_true_ood, combined))
        aupr = float(average_precision_score(y_true_ood, combined))
        fpr95 = _fpr_at_95_id_tpr(id_scores, ood_scores)
        results.append(
            {
                "method_name": name,
                "score_direction": direction,
                "calibration_auroc": round(auroc, 4),
                "calibration_aupr": round(aupr, 4),
                "fpr_at_95_id_tpr": round(fpr95, 4),
                "val_id_mean_score": round(float(np.mean(id_scores)), 4),
                "ood_cal_mean_score": round(float(np.mean(ood_scores)), 4),
                "notes": note,
            }
        )

    results.sort(key=lambda r: r["calibration_auroc"], reverse=True)
    return results


def save_distribution_comparison_plot(
    val_scored: dict[str, np.ndarray],
    ood_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Validation ID vs. OOD distributions for Max Confidence and Cosine/Mahalanobis distance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    categories = ["Food Organics", "Textile Trash", "Vegetation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    # Panel 1: Maximum Softmax Confidence
    axes[0].hist(val_scored["max_conf"], bins=20, alpha=0.55, density=True, label="Validation ID (n=518)", color="#1f77b4")
    for cat, color in zip(categories, ("#ff7f0e", "#2ca02c", "#d62728")):
        vals = [r["maximum_softmax_confidence"] for r in ood_rows if r["true_ood_category"] == cat]
        axes[0].hist(vals, bins=20, alpha=0.40, density=True, label=f"{cat} (n={len(vals)})", color=color)
    axes[0].set_title("Maximum Softmax Confidence")
    axes[0].set_xlabel("Confidence")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel 2: Cosine Distance to Train Centroids
    axes[1].hist(val_scored["min_cos_dist"], bins=20, alpha=0.55, density=True, label="Validation ID", color="#1f77b4")
    for cat, color in zip(categories, ("#ff7f0e", "#2ca02c", "#d62728")):
        vals = [r["min_cosine_distance"] for r in ood_rows if r["true_ood_category"] == cat]
        axes[1].hist(vals, bins=20, alpha=0.40, density=True, label=cat, color=color)
    axes[1].set_title("Cosine Feature Distance (768-D)")
    axes[1].set_xlabel("Min Cosine Distance")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    # Panel 3: Mahalanobis Feature Distance
    axes[2].hist(val_scored["min_mahal_dist"], bins=20, alpha=0.55, density=True, label="Validation ID", color="#1f77b4")
    for cat, color in zip(categories, ("#ff7f0e", "#2ca02c", "#d62728")):
        vals = [r["min_mahalanobis_distance"] for r in ood_rows if r["true_ood_category"] == cat]
        axes[2].hist(vals, bins=20, alpha=0.40, density=True, label=cat, color=color)
    axes[2].set_title("Mahalanobis Feature Distance (768-D)")
    axes[2].set_xlabel("Min Mahalanobis Distance")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8)

    fig.suptitle("SmartWaste AI - Phase 5 OOD Detection Feasibility: Validation ID vs. RealWaste OOD", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write rows to CSV with exact column ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def format_ood_audit_report(
    checkpoint_path: Path,
    sha256_before: str,
    sha256_after: str,
    summary_rows: list[dict[str, Any]],
    method_rows: list[dict[str, Any]],
    cal_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
) -> str:
    """Format `evaluation/results/ood_detection/ood_detection_audit.txt`."""
    latencies = [float(r["inference_time_ms"]) for r in ood_rows]
    cal_counts = dict(sorted(Counter(r["true_ood_category"] for r in cal_rows).items()))
    eval_counts = dict(sorted(Counter(r["true_ood_category"] for r in eval_rows).items()))
    best_method = method_rows[0]

    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 5, Step 1: OOD Detection Feasibility Audit Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Audit Scope & Safeguards")
    lines.append("-" * 78)
    lines.append(f"Checkpoint Evaluated:   {checkpoint_path} (unmodified)")
    lines.append(f"Checkpoint SHA-256:     {sha256_before} (after={sha256_after}, match={sha256_before == sha256_after})")
    lines.append(f"Total OOD Images:       {len(ood_rows)} (Food Organics=411, Textile Trash=318, Vegetation=436)")
    lines.append(
        f"CPU Inference Latency:  mean={statistics.mean(latencies):.2f} ms/img, "
        f"median={statistics.median(latencies):.2f} ms/img"
    )
    lines.append(
        "Isolation Guarantees:   Held-out 500-image test set was NOT accessed; OOD evaluation split "
        "was NOT used for method comparison or threshold tuning; no rejection threshold implemented yet."
    )
    lines.append("")

    lines.append("2. OOD Confidence & Prediction Analysis vs. Known Validation Split")
    lines.append("-" * 78)
    for row in summary_rows:
        lines.append(
            f"  - {row['dataset_group']:<23} (n={row['count']:>4}): "
            f"mean_conf={row['mean_confidence']:.4f}, median_conf={row['median_confidence']:.4f}, "
            f"mean_entropy={row['mean_entropy']:.4f} | "
            f">=0.60: {row['pct_conf_ge_0_60']:5.2f}%, "
            f">=0.80: {row['pct_conf_ge_0_80']:5.2f}%, "
            f">=0.90: {row['pct_conf_ge_0_90']:5.2f}%"
        )
        lines.append(f"      Predicted Material Mix: {row['predicted_distribution']}")
    lines.append("")

    lines.append("3. Safe OOD Experimental Split (Stratified, random_state=42)")
    lines.append("-" * 78)
    lines.append(
        f"  - OOD Calibration Partition (used below for candidate comparison): "
        f"n={len(cal_rows)} -> {cal_counts}"
    )
    lines.append(
        f"  - OOD Evaluation Partition (UNTOUCHED, reserved for future step): "
        f"n={len(eval_rows)} -> {eval_counts}"
    )
    lines.append(
        "  - In-Distribution Feature Reference: training/cache/train_features.pt (n=2,067)"
    )
    lines.append(
        "  - In-Distribution Validation Comparison: training/cache/validation_features.pt (n=518)"
    )
    lines.append("")

    lines.append("4. Candidate OOD Detection Methods (Validation ID vs. OOD Calibration Split Only)")
    lines.append("-" * 78)
    for m in method_rows:
        lines.append(
            f"  - {m['method_name']:<46} | AUROC={m['calibration_auroc']:.4f} | "
            f"AUPR={m['calibration_aupr']:.4f} | FPR@95%ID-TPR={m['fpr_at_95_id_tpr']:.4f} | "
            f"mean(ID)={m['val_id_mean_score']:.4f}, mean(OOD_cal)={m['ood_cal_mean_score']:.4f}"
        )
    lines.append("")

    lines.append("5. Key Findings & Limitations")
    lines.append("-" * 78)
    all_ood = next(r for r in summary_rows if r["dataset_group"] == "All_OOD_Combined")
    val_id = next(r for r in summary_rows if r["dataset_group"] == "Validation_ID (5-Class)")
    lines.append(
        f"  - Confident OOD predictions persist in the 5-class head: overall OOD mean confidence is "
        f"{all_ood['mean_confidence']:.4f} (vs. {val_id['mean_confidence']:.4f} on Validation ID), with "
        f"{all_ood['pct_conf_ge_0_60']:.2f}% of OOD images >=0.60 and {all_ood['pct_conf_ge_0_90']:.2f}% >=0.90."
    )
    lines.append(
        f"  - Strongest candidate detector on Validation ID vs. OOD Calibration is "
        f"`{best_method['method_name']}` (AUROC={best_method['calibration_auroc']:.4f}, "
        f"AUPR={best_method['calibration_aupr']:.4f}, FPR@95%ID-TPR={best_method['fpr_at_95_id_tpr']:.4f})."
    )
    lines.append(
        "  - Limitation 1: Because `validation_features.pt` (n=518) was also used for early stopping "
        "and head selection, ID confidence/feature scores on validation may be slightly optimistic."
    )
    lines.append(
        "  - Limitation 2: All RealWaste images share similar concrete-floor backgrounds, so feature-space "
        "distance can still show moderate overlap on visually textured OOD classes (such as Textile Trash vs. Paper/Cardboard)."
    )
    lines.append(
        "  - Limitation 3: No rejection threshold has been implemented or validated on the untouched OOD evaluation "
        "partition yet; this system is NOT production-ready for open-world OOD rejection."
    )
    lines.append("")

    lines.append("6. Recommended Next Experiment")
    lines.append("-" * 78)
    lines.append(
        f"  1. Calibrate a candidate OOD rejection rule using `{best_method['method_name']}` (and compare "
        "against MSP/Entropy or a combined Mahalanobis + Energy score) strictly on `Validation ID (518)` vs. "
        "`ood_calibration_manifest.csv (582)` to target a fixed ID retention rate (e.g., 95% ID TPR)."
    )
    lines.append(
        "  2. Evaluate that frozen threshold once on the untouched `ood_evaluation_manifest.csv (583)` and "
        "on the held-out test set only after calibration is locked."
    )
    lines.append("")
    return "\n".join(lines)


def run_ood_feasibility_audit(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    ood_csv_path: Path = DEFAULT_OOD_CSV,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    test_csv: Path | None = DEFAULT_TEST_CSV,
    expected_counts: dict[str, int] | None = None,
    expected_best_epoch: int | None = 29,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_NUM_THREADS,
    random_state: int = DEFAULT_RANDOM_STATE,
    calibration_fraction: float = DEFAULT_CALIBRATION_FRACTION,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run the Phase 5 Step 1 OOD detection feasibility audit."""
    configure_cpu_threads(num_threads)
    exp_counts = expected_counts if expected_counts is not None else EXPECTED_OOD_COUNTS

    head, _, sha256_before = verify_and_load_checkpoint(
        checkpoint_path=Path(checkpoint_path),
        expected_best_epoch=expected_best_epoch,
    )

    ood_items = load_and_verify_ood_manifest(
        ood_csv_path=Path(ood_csv_path),
        dataset_dir=Path(dataset_dir),
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        test_csv=test_csv,
        expected_counts=exp_counts,
    )

    cache_root = Path(cache_dir)
    train_bundle = load_cached_split(cache_root / "train_features.pt", expected_split="train")
    val_bundle = load_cached_split(cache_root / "validation_features.pt", expected_split="validation")

    feature_ref = fit_training_feature_reference(
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
    )
    val_scored = score_validation_id_split(
        val_features=val_bundle["features"],
        head=head,
        feature_ref=feature_ref,
    )

    model, processor, _ = load_model(model_id=model_id, device="cpu")
    vision_model = prepare_frozen_vision_backbone(model)

    ood_rows = run_ood_inference(
        ood_items=ood_items,
        vision_model=vision_model,
        processor=processor,
        head=head,
        feature_ref=feature_ref,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    sha256_after = compute_file_sha256(Path(checkpoint_path))
    if sha256_before != sha256_after:
        raise AssertionError("Checkpoint SHA-256 changed during OOD audit!")

    summary_rows = build_confidence_summary_rows(val_scored=val_scored, ood_rows=ood_rows)
    cal_rows, eval_rows = create_stratified_ood_split(
        ood_rows=ood_rows,
        calibration_fraction=calibration_fraction,
        random_state=random_state,
    )
    method_rows = evaluate_candidate_methods_on_calibration(
        val_scored=val_scored,
        ood_cal_rows=cal_rows,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ood_preds_csv = out_root / "new_head_ood_predictions.csv"
    summary_csv = out_root / "ood_confidence_summary.csv"
    methods_csv = out_root / "candidate_methods_comparison.csv"
    cal_manifest_csv = out_root / "ood_calibration_manifest.csv"
    eval_manifest_csv = out_root / "ood_evaluation_manifest.csv"
    dist_png = out_root / "ood_vs_validation_distributions.png"
    audit_txt = out_root / "ood_detection_audit.txt"

    write_csv(ood_rows, OOD_PREDICTIONS_COLUMNS, ood_preds_csv)
    write_csv(summary_rows, CONFIDENCE_SUMMARY_COLUMNS, summary_csv)
    write_csv(method_rows, CANDIDATE_METHOD_COLUMNS, methods_csv)
    write_csv(
        [
            {
                "image_path": r["image_path"],
                "true_ood_category": r["true_ood_category"],
                "ood_partition": "ood_calibration",
            }
            for r in cal_rows
        ],
        SPLIT_MANIFEST_COLUMNS,
        cal_manifest_csv,
    )
    write_csv(
        [
            {
                "image_path": r["image_path"],
                "true_ood_category": r["true_ood_category"],
                "ood_partition": "ood_evaluation_untouched",
            }
            for r in eval_rows
        ],
        SPLIT_MANIFEST_COLUMNS,
        eval_manifest_csv,
    )
    save_distribution_comparison_plot(val_scored=val_scored, ood_rows=ood_rows, output_path=dist_png)

    audit_text = format_ood_audit_report(
        checkpoint_path=Path(checkpoint_path),
        sha256_before=sha256_before,
        sha256_after=sha256_after,
        summary_rows=summary_rows,
        method_rows=method_rows,
        cal_rows=cal_rows,
        eval_rows=eval_rows,
        ood_rows=ood_rows,
    )
    audit_txt.write_text(audit_text, encoding="utf-8")

    return {
        "summary_rows": summary_rows,
        "method_rows": method_rows,
        "calibration_count": len(cal_rows),
        "evaluation_count": len(eval_rows),
        "artifacts": {
            "new_head_ood_predictions_csv": ood_preds_csv,
            "ood_confidence_summary_csv": summary_csv,
            "candidate_methods_comparison_csv": methods_csv,
            "ood_calibration_manifest_csv": cal_manifest_csv,
            "ood_evaluation_manifest_csv": eval_manifest_csv,
            "ood_vs_validation_distributions_png": dist_png,
            "ood_detection_audit_txt": audit_txt,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 5 Step 1): OOD detection feasibility audit."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--ood-csv", type=Path, default=DEFAULT_OOD_CSV)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_ood_feasibility_audit(
        checkpoint_path=args.checkpoint,
        ood_csv_path=args.ood_csv,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        random_state=args.random_state,
        show_progress=not args.no_progress,
    )
    print(result["artifacts"]["ood_detection_audit_txt"].read_text(encoding="utf-8"))
    for name, path in result["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
