"""Phase 5, Step 2 (Part B): Final OOD Rejection Evaluation Using Locked Thresholds.

Loads frozen thresholds strictly from `locked_thresholds.json` (never recalculates
or tunes thresholds) and evaluates once on:
  - Held-out ID test set: 500 images (`evaluation/results/five_class_predictions.csv`)
  - Untouched OOD evaluation set: 583 images (`evaluation/results/ood_detection/ood_evaluation_manifest.csv`)

Saves `final_ood_rejection_report.txt`, `final_ood_rejection_metrics.csv`, and
`final_ood_rejection_confusion_matrix.png` under `evaluation/results/ood_detection/`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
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
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from evaluation.final_test_evaluation import (
    compute_file_sha256,
    validate_test_dataset_integrity,
    verify_and_load_checkpoint,
)
from evaluation.ood_feasibility_audit import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    fit_training_feature_reference,
    score_features_and_logits,
)
from model import load_model
from training.extract_features import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    configure_cpu_threads,
    extract_mean_pooled_batch,
    get_process_memory_mb,
    load_manifest_records,
    prepare_frozen_vision_backbone,
)
from training.train_head import load_cached_split
from utils.preprocessing import load_rgb_image

DEFAULT_LOCKED_JSON = DEFAULT_OUTPUT_DIR / "locked_thresholds.json"
DEFAULT_ID_TEST_CSV = PROJECT_ROOT / "evaluation" / "results" / "five_class_predictions.csv"
DEFAULT_FINAL_TEST_PREDS_CSV = (
    PROJECT_ROOT / "evaluation" / "results" / "final_test" / "new_head_test_predictions.csv"
)
DEFAULT_OOD_EVAL_MANIFEST = DEFAULT_OUTPUT_DIR / "ood_evaluation_manifest.csv"
DEFAULT_OOD_CAL_MANIFEST = DEFAULT_OUTPUT_DIR / "ood_calibration_manifest.csv"

DEFAULT_BATCH_SIZE = 2
DEFAULT_NUM_THREADS = 4

FINAL_METRICS_CSV_COLUMNS = [
    "method_key",
    "method_name",
    "ood_scope",
    "id_count",
    "ood_count",
    "id_retention_rate",
    "id_false_rejection_rate",
    "ood_rejection_rate",
    "ood_false_acceptance_rate",
    "auroc",
    "aupr",
    "locked_threshold",
]


def _resolve_image_path(image_path_str: str, dataset_dir: Path) -> Path:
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
        f"Image '{image_path_str}' not found under '{dataset_dir}' or '{PROJECT_ROOT}'."
    )


def load_locked_thresholds_config(locked_json_path: Path) -> dict[str, Any]:
    """Load and validate frozen `locked_thresholds.json` without recalculating thresholds."""
    if not locked_json_path.exists():
        raise FileNotFoundError(f"Locked thresholds JSON not found: {locked_json_path}")
    payload = json.loads(locked_json_path.read_text(encoding="utf-8"))
    required_methods = {"mahalanobis_only", "mahalanobis_plus_entropy", "mahalanobis_plus_energy"}
    if set(payload.get("methods", {}).keys()) != required_methods:
        raise ValueError(
            f"Locked config methods mismatch: {set(payload.get('methods', {}).keys())}"
        )
    return payload


def load_and_verify_ood_eval_items(
    ood_eval_manifest: Path,
    ood_cal_manifest: Path | None,
    dataset_dir: Path,
    id_test_items: list[dict[str, Any]],
    expected_ood_total: int | None = 583,
) -> list[dict[str, Any]]:
    """Verify untouched OOD evaluation manifest has zero overlap with OOD calibration or ID sets."""
    if not ood_eval_manifest.exists():
        raise FileNotFoundError(f"OOD evaluation manifest not found: {ood_eval_manifest}")

    with ood_eval_manifest.open("r", encoding="utf-8", newline="") as handle:
        eval_rows = list(csv.DictReader(handle))
    if expected_ood_total is not None and len(eval_rows) != expected_ood_total:
        raise ValueError(
            f"Expected {expected_ood_total} OOD evaluation rows, found {len(eval_rows)}."
        )

    cal_paths: set[str] = set()
    if ood_cal_manifest is not None and ood_cal_manifest.exists():
        with ood_cal_manifest.open("r", encoding="utf-8", newline="") as handle:
            cal_paths = {r["image_path"] for r in csv.DictReader(handle)}

    id_abs = {os.path.normcase(str(item["resolved_path"].resolve())) for item in id_test_items}
    seen_abs: set[str] = set()
    verified: list[dict[str, Any]] = []

    for row in eval_rows:
        if row.get("ood_partition") != "ood_evaluation_untouched":
            raise ValueError(f"Unexpected ood_partition '{row.get('ood_partition')}' in {ood_eval_manifest}.")
        if row["image_path"] in cal_paths:
            raise ValueError(f"OOD evaluation path '{row['image_path']}' overlaps with calibration split!")

        resolved = _resolve_image_path(row["image_path"], dataset_dir=dataset_dir)
        norm_abs = os.path.normcase(str(resolved.resolve()))
        if norm_abs in seen_abs:
            raise ValueError(f"Duplicate path in OOD evaluation manifest: {resolved}")
        if norm_abs in id_abs:
            raise ValueError(f"OOD evaluation path overlaps with ID test set: {resolved}")
        seen_abs.add(norm_abs)

        verified.append(
            {
                "image_path": row["image_path"],
                "resolved_path": resolved,
                "category": row["true_ood_category"].strip(),
            }
        )

    return verified


def score_image_items_cpu(
    items: list[dict[str, Any]],
    vision_model: Any,
    processor: Any,
    head: Any,
    feature_ref: dict[str, Any],
    batch_size: int = DEFAULT_BATCH_SIZE,
    desc: str = "Scoring images (CPU)",
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract frozen SigLIP features + head logits incrementally and return raw OOD scores."""
    head.eval()
    vision_model.eval()
    mahal_list: list[float] = []
    ent_list: list[float] = []
    energy_list: list[float] = []
    latencies: list[float] = []
    categories: list[str] = []

    indices = list(range(0, len(items), batch_size))
    iterator = tqdm(indices, desc=desc, unit="batch") if show_progress else indices

    for start in iterator:
        batch = items[start : start + batch_size]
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
        per_img_ms = ((time.perf_counter() - t0) * 1000.0) / len(batch)

        mahal_list.extend(scored["min_mahal_dist"].tolist())
        ent_list.extend(scored["entropy"].tolist())
        energy_list.extend(scored["energy"].tolist())
        latencies.extend([per_img_ms] * len(batch))
        categories.extend([str(item.get("category", item.get("true_label", ""))) for item in batch])

        del encoded, pixel_values, features, logits
        gc.collect()

    return {
        "min_mahal_dist": np.array(mahal_list, dtype=np.float64),
        "entropy": np.array(ent_list, dtype=np.float64),
        "energy": np.array(energy_list, dtype=np.float64),
        "latencies_ms": latencies,
        "categories": categories,
    }


def compute_method_scores(
    raw_scores: dict[str, np.ndarray],
    method_cfg: dict[str, Any],
) -> np.ndarray:
    """Apply locked score definition and standardization parameters verbatim."""
    if method_cfg["score_type"] == "single":
        return raw_scores["min_mahal_dist"]

    std = method_cfg["standardization"]
    z_mahal = (raw_scores["min_mahal_dist"] - std["mahalanobis_id_mean"]) / std["mahalanobis_id_std"]
    sec_key = method_cfg["secondary_feature"]
    z_sec = (raw_scores[sec_key] - std["secondary_id_mean"]) / std["secondary_id_std"]
    return float(method_cfg["w_mahalanobis"]) * z_mahal + float(method_cfg["w_secondary"]) * z_sec


def evaluate_locked_method_on_subsets(
    method_cfg: dict[str, Any],
    id_raw: dict[str, Any],
    ood_raw: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a locked method on Combined OOD and each individual OOD category."""
    id_scores = compute_method_scores(id_raw, method_cfg)
    ood_scores = compute_method_scores(ood_raw, method_cfg)
    threshold = float(method_cfg["threshold"])

    id_accepted = id_scores <= threshold
    ood_rejected = ood_scores > threshold

    def _subset_metrics(scope_name: str, ood_mask: np.ndarray) -> dict[str, Any]:
        sub_ood = ood_scores[ood_mask]
        sub_rej = ood_rejected[ood_mask]
        y_true = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(sub_ood), dtype=int)])
        y_score = np.concatenate([id_scores, sub_ood])
        y_pred_ood = np.concatenate([(~id_accepted).astype(int), sub_rej.astype(int)])

        id_ret = float(np.mean(id_accepted))
        ood_rej = float(np.mean(sub_rej))
        cm = confusion_matrix(y_true, y_pred_ood, labels=[0, 1])

        return {
            "method_key": method_cfg["method_key"],
            "method_name": method_cfg["display_name"],
            "ood_scope": scope_name,
            "id_count": len(id_scores),
            "ood_count": len(sub_ood),
            "id_retention_rate": id_ret,
            "id_false_rejection_rate": 1.0 - id_ret,
            "ood_rejection_rate": ood_rej,
            "ood_false_acceptance_rate": 1.0 - ood_rej,
            "auroc": float(roc_auc_score(y_true, y_score)),
            "aupr": float(average_precision_score(y_true, y_score)),
            "locked_threshold": threshold,
            "confusion_matrix": cm,
        }

    ood_cats = np.array(ood_raw["categories"])
    results = [_subset_metrics("All_OOD_Combined", np.ones(len(ood_scores), dtype=bool))]
    for cat in sorted(set(ood_cats.tolist())):
        results.append(_subset_metrics(cat, ood_cats == cat))
    return {
        "combined": results[0],
        "all_rows": results,
    }


def save_rejection_confusion_matrix_plot(
    combined_results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot 2x2 ID-vs-OOD acceptance/rejection confusion matrices for all 3 locked methods."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(combined_results), figsize=(15.5, 4.8), dpi=150)
    axes_list = np.atleast_1d(axes).tolist()

    for ax, res in zip(axes_list, combined_results):
        cm = res["confusion_matrix"]
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Accepted (ID)", "Rejected (OOD)"])
        ax.set_yticklabels(["True ID (n=500)" if res["id_count"] == 500 else f"True ID (n={res['id_count']})", f"True OOD (n={res['ood_count']})"])
        ax.set_xlabel("Detector Decision")
        ax.set_ylabel("Ground Truth")
        ax.set_title(
            f"{res['method_name']}\n"
            f"ID Ret: {res['id_retention_rate']:.1%} | OOD Rej: {res['ood_rejection_rate']:.1%} | AUROC: {res['auroc']:.3f}",
            fontsize=9.5,
        )

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(2):
            for j in range(2):
                cnt = int(cm[i, j])
                pct = cm_norm[i, j] * 100.0
                ax.text(
                    j,
                    i,
                    f"{cnt}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cnt > thresh else "black",
                    fontsize=10,
                )

    fig.suptitle(
        "SmartWaste AI - Final Held-Out OOD Rejection Confusion Matrices (Locked Thresholds)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write rows to CSV with exact column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def format_final_ood_report(
    locked_cfg: dict[str, Any],
    sha_ckpt_after: str,
    all_method_evals: list[dict[str, Any]],
    id_raw: dict[str, Any],
    ood_raw: dict[str, Any],
    peak_rss_mb: float | None,
) -> str:
    """Format `final_ood_rejection_report.txt` distinguishing calibration vs. final evaluation."""
    all_latencies = id_raw["latencies_ms"] + ood_raw["latencies_ms"]
    sha_ckpt_before = locked_cfg["checkpoint"]["sha256"]

    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 5, Step 2: Final OOD Rejection Evaluation Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Locked Configuration & Integrity Verification")
    lines.append("-" * 78)
    lines.append(f"Checkpoint Path:         {locked_cfg['checkpoint']['path']}")
    lines.append(f"Checkpoint SHA-256:      {sha_ckpt_before} (after={sha_ckpt_after}, unchanged={sha_ckpt_before == sha_ckpt_after})")
    lines.append(f"Target ID Retention:     {locked_cfg['target_id_retention']:.2%} (calibrated strictly on validation + OOD cal)")
    lines.append(f"Random Seed:             {locked_cfg['random_state']}")
    lines.append(f"Final ID Eval Set:       {len(id_raw['latencies_ms'])} held-out test images (five_class_predictions.csv)")
    lines.append(
        f"Final OOD Eval Set:      {len(ood_raw['latencies_ms'])} untouched OOD images "
        f"({dict(sorted(Counter(ood_raw['categories']).items()))})"
    )
    lines.append(
        f"CPU Inference Latency:   mean={statistics.mean(all_latencies):.2f} ms/img, "
        f"median={statistics.median(all_latencies):.2f} ms/img"
    )
    lines.append(
        f"Peak Process RSS:        {f'{peak_rss_mb:.2f} MB' if peak_rss_mb is not None else 'Unavailable'}"
    )
    lines.append("")

    lines.append("2. Calibration vs. Final Evaluation Comparison (Combined OOD)")
    lines.append("-" * 78)
    for m_eval in all_method_evals:
        comb = m_eval["combined"]
        cal_m = locked_cfg["methods"][comb["method_key"]]["calibration_metrics"]
        lines.append(f"  Method: {comb['method_name']} (locked threshold={comb['locked_threshold']:.6f})")
        lines.append(
            f"    [Calibration: Val ID vs OOD Cal] "
            f"ID Ret={cal_m['id_retention_rate']:.2%}, OOD Rej={cal_m['ood_rejection_rate']:.2%}, "
            f"AUROC={cal_m['auroc']:.4f}, AUPR={cal_m['aupr']:.4f}"
        )
        lines.append(
            f"    [Final Eval: Test ID vs OOD Eval] "
            f"ID Ret={comb['id_retention_rate']:.2%} (FRR={comb['id_false_rejection_rate']:.2%}), "
            f"OOD Rej={comb['ood_rejection_rate']:.2%} (FAR={comb['ood_false_acceptance_rate']:.2%}), "
            f"AUROC={comb['auroc']:.4f}, AUPR={comb['aupr']:.4f}"
        )
        cm = comb["confusion_matrix"]
        lines.append(
            f"    Final Confusion Matrix [[ID_Accept, ID_Reject], [OOD_Accept, OOD_Reject]]: "
            f"[[{int(cm[0, 0])}, {int(cm[0, 1])}], [{int(cm[1, 0])}, {int(cm[1, 1])}]]"
        )
        lines.append("")

    lines.append("3. Final OOD Evaluation Breakdown by Unsupported Category")
    lines.append("-" * 78)
    for m_eval in all_method_evals:
        lines.append(f"  {m_eval['combined']['method_name']}:")
        for row in m_eval["all_rows"]:
            if row["ood_scope"] == "All_OOD_Combined":
                continue
            lines.append(
                f"    - {row['ood_scope']:<15} (n={row['ood_count']:>3}): "
                f"OOD Rejection={row['ood_rejection_rate']:6.2%} | "
                f"OOD False Accept={row['ood_false_acceptance_rate']:6.2%} | "
                f"AUROC={row['auroc']:.4f} | AUPR={row['aupr']:.4f}"
            )
        lines.append("")

    lines.append("4. Honest Assessment & Limitations")
    lines.append("-" * 78)
    mahal_comb = all_method_evals[0]["combined"]
    per_cat = {r["ood_scope"]: r for r in all_method_evals[0]["all_rows"]}
    hardest_cat = min(
        (c for c in per_cat if c != "All_OOD_Combined"),
        key=lambda c: per_cat[c]["ood_rejection_rate"],
    )
    lines.append(
        f"  - 95% ID Retention Target: Under Mahalanobis-only, final held-out ID retention is "
        f"{mahal_comb['id_retention_rate']:.2%} (target=95.00%, false rejection rate={mahal_comb['id_false_rejection_rate']:.2%})."
    )
    lines.append(
        f"  - OOD Rejection on Untouched Split: Combined OOD rejection is {mahal_comb['ood_rejection_rate']:.2%} "
        f"(false acceptance rate={mahal_comb['ood_false_acceptance_rate']:.2%}, AUROC={mahal_comb['auroc']:.4f})."
    )
    lines.append(
        f"  - Hardest OOD Category: `{hardest_cat}` remains the hardest category "
        f"(Mahalanobis-only rejection={per_cat[hardest_cat]['ood_rejection_rate']:.2%}, "
        f"false acceptance={per_cat[hardest_cat]['ood_false_acceptance_rate']:.2%})."
    )
    lines.append(
        "  - Deployment Verdict: Suitable for research benchmarking only — NOT production-ready. "
        "Even the best detector still allows substantial false acceptance on visually overlapping OOD waste "
        "(especially Textile Trash), and all splits originate from a single facility (RealWaste / Whyte's Gully). "
        "External multi-environment validation is required before any operational deployment."
    )
    lines.append("")
    return "\n".join(lines)


def run_final_ood_evaluation(
    locked_json_path: Path = DEFAULT_LOCKED_JSON,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    id_test_csv: Path = DEFAULT_ID_TEST_CSV,
    final_test_preds_csv: Path | None = DEFAULT_FINAL_TEST_PREDS_CSV,
    ood_eval_manifest: Path = DEFAULT_OOD_EVAL_MANIFEST,
    ood_cal_manifest: Path | None = DEFAULT_OOD_CAL_MANIFEST,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_NUM_THREADS,
    expected_id_total: int = 500,
    expected_id_per_class: int = 100,
    expected_ood_total: int | None = 583,
    expected_best_epoch: int | None = 29,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run final OOD rejection evaluation using strictly frozen thresholds."""
    configure_cpu_threads(num_threads)
    locked_cfg = load_locked_thresholds_config(Path(locked_json_path))

    head, _, sha_ckpt_before = verify_and_load_checkpoint(
        checkpoint_path=Path(checkpoint_path),
        expected_best_epoch=expected_best_epoch,
    )
    if sha_ckpt_before != locked_cfg["checkpoint"]["sha256"]:
        raise AssertionError("Checkpoint SHA-256 does not match locked_thresholds.json!")

    # Verify held-out ID test manifest matches existing final test evaluation
    with Path(id_test_csv).open("r", encoding="utf-8", newline="") as handle:
        id_rows = list(csv.DictReader(handle))
    if final_test_preds_csv is not None and Path(final_test_preds_csv).exists():
        with Path(final_test_preds_csv).open("r", encoding="utf-8", newline="") as handle:
            final_rows = list(csv.DictReader(handle))
        if [r["image_path"] for r in id_rows] != [r["image_path"] for r in final_rows]:
            raise ValueError("Held-out ID test paths do not match final_test/new_head_test_predictions.csv!")

    id_test_items = validate_test_dataset_integrity(
        baseline_rows=id_rows,
        dataset_dir=Path(dataset_dir),
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        expected_total=expected_id_total,
        expected_per_class=expected_id_per_class,
    )
    ood_eval_items = load_and_verify_ood_eval_items(
        ood_eval_manifest=Path(ood_eval_manifest),
        ood_cal_manifest=Path(ood_cal_manifest) if ood_cal_manifest else None,
        dataset_dir=Path(dataset_dir),
        id_test_items=id_test_items,
        expected_ood_total=expected_ood_total,
    )

    train_pt = Path(cache_dir) / "train_features.pt"
    train_bundle = load_cached_split(train_pt, expected_split="train")
    if compute_file_sha256(train_pt) != locked_cfg["calibration_datasets"]["train_features_sha256"]:
        raise AssertionError("train_features.pt SHA-256 does not match locked_thresholds.json!")

    feature_ref = fit_training_feature_reference(
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        cov_reg=float(locked_cfg["cov_regularization"]),
    )

    model, processor, _ = load_model(model_id=model_id, device="cpu")
    vision_model = prepare_frozen_vision_backbone(model)

    id_raw = score_image_items_cpu(
        items=id_test_items,
        vision_model=vision_model,
        processor=processor,
        head=head,
        feature_ref=feature_ref,
        batch_size=batch_size,
        desc="Final Eval: Held-out ID test (CPU)",
        show_progress=show_progress,
    )
    ood_raw = score_image_items_cpu(
        items=ood_eval_items,
        vision_model=vision_model,
        processor=processor,
        head=head,
        feature_ref=feature_ref,
        batch_size=batch_size,
        desc="Final Eval: Untouched OOD eval (CPU)",
        show_progress=show_progress,
    )

    _, peak_rss_mb = get_process_memory_mb()
    sha_ckpt_after = compute_file_sha256(Path(checkpoint_path))
    if sha_ckpt_after != sha_ckpt_before:
        raise AssertionError("Checkpoint SHA-256 changed during final OOD evaluation!")

    method_order = ("mahalanobis_only", "mahalanobis_plus_entropy", "mahalanobis_plus_energy")
    all_method_evals = [
        evaluate_locked_method_on_subsets(locked_cfg["methods"][k], id_raw=id_raw, ood_raw=ood_raw)
        for k in method_order
    ]

    flat_metric_rows = [row for m_eval in all_method_evals for row in m_eval["all_rows"]]
    combined_results = [m_eval["combined"] for m_eval in all_method_evals]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_root / "final_ood_rejection_metrics.csv"
    cm_png = out_root / "final_ood_rejection_confusion_matrix.png"
    report_txt = out_root / "final_ood_rejection_report.txt"

    write_csv(flat_metric_rows, FINAL_METRICS_CSV_COLUMNS, metrics_csv)
    save_rejection_confusion_matrix_plot(combined_results, cm_png)
    report_txt.write_text(
        format_final_ood_report(
            locked_cfg=locked_cfg,
            sha_ckpt_after=sha_ckpt_after,
            all_method_evals=all_method_evals,
            id_raw=id_raw,
            ood_raw=ood_raw,
            peak_rss_mb=peak_rss_mb,
        ),
        encoding="utf-8",
    )

    return {
        "all_method_evals": all_method_evals,
        "peak_rss_mb": peak_rss_mb,
        "artifacts": {
            "final_ood_rejection_metrics_csv": metrics_csv,
            "final_ood_rejection_confusion_matrix_png": cm_png,
            "final_ood_rejection_report_txt": report_txt,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 5 Step 2): Final OOD rejection evaluation with locked thresholds."
    )
    parser.add_argument("--locked-json", type=Path, default=DEFAULT_LOCKED_JSON)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--id-test-csv", type=Path, default=DEFAULT_ID_TEST_CSV)
    parser.add_argument("--ood-eval-manifest", type=Path, default=DEFAULT_OOD_EVAL_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_final_ood_evaluation(
        locked_json_path=args.locked_json,
        checkpoint_path=args.checkpoint,
        cache_dir=args.cache_dir,
        id_test_csv=args.id_test_csv,
        ood_eval_manifest=args.ood_eval_manifest,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        show_progress=not args.no_progress,
    )
    print(result["artifacts"]["final_ood_rejection_report_txt"].read_text(encoding="utf-8"))
    for name, path in result["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
