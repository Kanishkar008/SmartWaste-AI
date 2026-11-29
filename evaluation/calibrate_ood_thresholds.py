"""Phase 5, Step 2 (Part A): OOD Threshold Calibration and Locking.

Calibrates rejection thresholds for three OOD detection rules at a target
95% in-distribution (ID) retention rate using ONLY:
  - ID calibration: `training/cache/validation_features.pt` (518 images)
  - OOD calibration: `evaluation/results/ood_detection/ood_calibration_manifest.csv` (582 images)
  - Feature reference: `training/cache/train_features.pt` (2,067 images)

Does NOT access the 500-image held-out test set or the 583-image untouched OOD
evaluation partition. Locks all thresholds, standardization parameters, weights,
and dataset identifiers into `evaluation/results/ood_detection/locked_thresholds.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ood_feasibility_audit import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_OUTPUT_DIR,
    fit_training_feature_reference,
    score_validation_id_split,
)
from training.extract_features import DEFAULT_CACHE_DIR
from training.train_head import load_cached_split, load_trained_head_checkpoint

DEFAULT_OOD_PREDS_CSV = DEFAULT_OUTPUT_DIR / "new_head_ood_predictions.csv"
DEFAULT_OOD_CAL_MANIFEST = DEFAULT_OUTPUT_DIR / "ood_calibration_manifest.csv"
DEFAULT_OOD_EVAL_MANIFEST = DEFAULT_OUTPUT_DIR / "ood_evaluation_manifest.csv"
DEFAULT_LOCKED_JSON = DEFAULT_OUTPUT_DIR / "locked_thresholds.json"
DEFAULT_CAL_REPORT = DEFAULT_OUTPUT_DIR / "threshold_calibration_report.txt"

TARGET_ID_RETENTION = 0.95
RANDOM_STATE = 42
COV_REG = 1e-4
WEIGHT_GRID_STEP = 0.05


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ood_calibration_scores(
    ood_cal_manifest: Path,
    ood_eval_manifest: Path | None,
    ood_preds_csv: Path,
) -> tuple[dict[str, np.ndarray], list[dict[str, str]]]:
    """Load precomputed OOD scores strictly for the `ood_calibration` partition."""
    if not ood_cal_manifest.exists():
        raise FileNotFoundError(f"OOD calibration manifest not found: {ood_cal_manifest}")
    if not ood_preds_csv.exists():
        raise FileNotFoundError(f"OOD predictions CSV not found: {ood_preds_csv}")

    with ood_cal_manifest.open("r", encoding="utf-8", newline="") as handle:
        cal_rows = list(csv.DictReader(handle))
    cal_paths = {r["image_path"] for r in cal_rows}
    if not cal_rows:
        raise ValueError("OOD calibration manifest is empty.")

    if ood_eval_manifest is not None and ood_eval_manifest.exists():
        with ood_eval_manifest.open("r", encoding="utf-8", newline="") as handle:
            eval_paths = {r["image_path"] for r in csv.DictReader(handle)}
        overlap = cal_paths & eval_paths
        if overlap:
            raise ValueError(
                f"Data separation failure: {len(overlap)} paths overlap between "
                "ood_calibration_manifest and ood_evaluation_manifest."
            )

    with ood_preds_csv.open("r", encoding="utf-8", newline="") as handle:
        preds_by_path = {row["image_path"]: row for row in csv.DictReader(handle)}

    missing = [p for p in cal_paths if p not in preds_by_path]
    if missing:
        raise ValueError(f"Missing {len(missing)} calibration paths in {ood_preds_csv}.")

    ordered_cal_rows = [preds_by_path[r["image_path"]] for r in cal_rows]
    scores = {
        "min_mahal_dist": np.array(
            [float(r["min_mahalanobis_distance"]) for r in ordered_cal_rows], dtype=np.float64
        ),
        "entropy": np.array([float(r["entropy"]) for r in ordered_cal_rows], dtype=np.float64),
        "energy": np.array([float(r["energy_score"]) for r in ordered_cal_rows], dtype=np.float64),
    }
    return scores, ordered_cal_rows


def _evaluate_binary_rule(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Evaluate `score <= threshold -> ID (accept), score > threshold -> OOD (reject)`."""
    id_retention = float(np.mean(id_scores <= threshold))
    id_false_reject = 1.0 - id_retention
    ood_rejection = float(np.mean(ood_scores > threshold))
    ood_false_accept = 1.0 - ood_rejection

    y_true = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)])
    combined = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_true, combined))
    aupr = float(average_precision_score(y_true, combined))

    return {
        "id_retention_rate": id_retention,
        "id_false_rejection_rate": id_false_reject,
        "ood_rejection_rate": ood_rejection,
        "ood_false_acceptance_rate": ood_false_accept,
        "auroc": auroc,
        "aupr": aupr,
    }


def calibrate_single_score_method(
    method_key: str,
    display_name: str,
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    target_id_retention: float = TARGET_ID_RETENTION,
) -> dict[str, Any]:
    """Calibrate threshold at `target_id_retention` where larger score => more OOD."""
    # Direction check: OOD mean should exceed ID mean for valid OOD scoring
    if float(np.mean(ood_scores)) <= float(np.mean(id_scores)):
        raise ValueError(
            f"Score direction check failed for '{method_key}': "
            f"mean(OOD)={np.mean(ood_scores):.4f} <= mean(ID)={np.mean(id_scores):.4f}."
        )

    threshold = float(np.quantile(id_scores, target_id_retention))
    metrics = _evaluate_binary_rule(id_scores, ood_scores, threshold)

    return {
        "method_key": method_key,
        "display_name": display_name,
        "score_type": "single",
        "direction": "higher_means_more_ood (reject if score > threshold)",
        "threshold": threshold,
        "target_id_retention": target_id_retention,
        "calibration_metrics": metrics,
        "id_score_mean": float(np.mean(id_scores)),
        "id_score_std": float(np.std(id_scores, ddof=0)),
        "ood_cal_score_mean": float(np.mean(ood_scores)),
    }


def calibrate_combined_method(
    method_key: str,
    display_name: str,
    secondary_key: str,
    id_mahal: np.ndarray,
    ood_mahal: np.ndarray,
    id_sec: np.ndarray,
    ood_sec: np.ndarray,
    target_id_retention: float = TARGET_ID_RETENTION,
    weight_step: float = WEIGHT_GRID_STEP,
) -> dict[str, Any]:
    """Calibrate standardized linear combination S(x) = w * z_mahal(x) + (1-w) * z_sec(x).

    Standardization mean/std are fitted strictly on ID calibration (`validation_features.pt`).
    Weight w in [0, 1] is selected strictly on (ID calibration, OOD calibration) to
    maximize OOD rejection rate at the 95% ID retention quantile threshold (tie-break by AUROC).
    """
    mu_m = float(np.mean(id_mahal))
    sd_m = float(np.std(id_mahal, ddof=0)) or 1.0
    mu_s = float(np.mean(id_sec))
    sd_s = float(np.std(id_sec, ddof=0)) or 1.0

    z_id_m = (id_mahal - mu_m) / sd_m
    z_ood_m = (ood_mahal - mu_m) / sd_m
    z_id_s = (id_sec - mu_s) / sd_s
    z_ood_s = (ood_sec - mu_s) / sd_s

    weights = [round(x, 4) for x in np.arange(0.0, 1.0 + 1e-9, weight_step)]
    best_candidate: dict[str, Any] | None = None
    grid_records: list[dict[str, float]] = []

    for w in weights:
        w_sec = round(1.0 - w, 4)
        comb_id = w * z_id_m + w_sec * z_id_s
        comb_ood = w * z_ood_m + w_sec * z_ood_s
        tau = float(np.quantile(comb_id, target_id_retention))
        m = _evaluate_binary_rule(comb_id, comb_ood, tau)
        grid_records.append(
            {
                "w_mahalanobis": w,
                "w_secondary": w_sec,
                "threshold": tau,
                "ood_rejection_rate": m["ood_rejection_rate"],
                "id_retention_rate": m["id_retention_rate"],
                "auroc": m["auroc"],
            }
        )
        key_tuple = (m["ood_rejection_rate"], m["auroc"])
        if best_candidate is None or key_tuple > best_candidate["sort_key"]:
            best_candidate = {
                "sort_key": key_tuple,
                "w_mahalanobis": w,
                "w_secondary": w_sec,
                "threshold": tau,
                "metrics": m,
            }

    assert best_candidate is not None
    return {
        "method_key": method_key,
        "display_name": display_name,
        "score_type": "z_standardized_linear_combination",
        "secondary_feature": secondary_key,
        "direction": "higher_means_more_ood (reject if score > threshold)",
        "standardization": {
            "mahalanobis_id_mean": mu_m,
            "mahalanobis_id_std": sd_m,
            "secondary_id_mean": mu_s,
            "secondary_id_std": sd_s,
        },
        "w_mahalanobis": best_candidate["w_mahalanobis"],
        "w_secondary": best_candidate["w_secondary"],
        "threshold": best_candidate["threshold"],
        "target_id_retention": target_id_retention,
        "calibration_metrics": best_candidate["metrics"],
        "grid_search_summary": grid_records,
    }


def format_calibration_report(config_payload: dict[str, Any]) -> str:
    """Format `threshold_calibration_report.txt`."""
    cal_data = config_payload["calibration_datasets"]
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 5, Step 2: OOD Threshold Calibration Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Calibration Datasets & Strict Isolation")
    lines.append("-" * 78)
    lines.append(f"ID Reference (Cov/Centroids): {cal_data['train_features_path']} (n={cal_data['train_count']})")
    lines.append(f"ID Calibration Set:           {cal_data['val_features_path']} (n={cal_data['val_count']})")
    lines.append(
        f"OOD Calibration Set:          {cal_data['ood_calibration_manifest']} "
        f"(n={cal_data['ood_calibration_count']}, counts={cal_data['ood_calibration_category_counts']})"
    )
    lines.append(f"Target ID Retention Rate:     {config_payload['target_id_retention']:.2%}")
    lines.append(f"Random Seed (OOD Split):      {config_payload['random_state']}")
    lines.append(
        "Isolation Guarantee:          Held-out 500-image ID test set and 583-image OOD evaluation "
        "manifest were NOT accessed during calibration."
    )
    lines.append("")

    lines.append("2. Score Definitions & Direction")
    lines.append("-" * 78)
    lines.append(
        "  - Mahalanobis Distance: min_c sqrt((z - mu_c)^T Sigma^-1 (z - mu_c)) in 768-D frozen SigLIP "
        f"space (cov_reg={COV_REG}). Larger distance => more OOD."
    )
    lines.append(
        "  - Predictive Entropy:   -sum_c p_c log(p_c). Larger entropy => higher uncertainty / more OOD."
    )
    lines.append(
        "  - Energy Score:         -log(sum_c exp(logit_c)) at T=1.0. Less negative (larger) => more OOD."
    )
    lines.append(
        "  - Combined Methods:     S(x) = w * z_mahal(x) + (1 - w) * z_sec(x), standardized strictly "
        "by ID calibration mean/std; w in [0.00, 1.00] (step 0.05) selected to maximize OOD calibration "
        "rejection at the 95% ID calibration quantile threshold."
    )
    lines.append("")

    lines.append("3. Calibrated Methods & Locked Thresholds")
    lines.append("-" * 78)
    for method in config_payload["methods"].values():
        m = method["calibration_metrics"]
        lines.append(f"  Method: {method['display_name']} ({method['method_key']})")
        if method["score_type"] == "z_standardized_linear_combination":
            std = method["standardization"]
            lines.append(
                f"    Selected Weights:  w_mahal={method['w_mahalanobis']:.2f}, "
                f"w_{method['secondary_feature']}={method['w_secondary']:.2f}"
            )
            lines.append(
                f"    ID Standardization: mahal=({std['mahalanobis_id_mean']:.4f}, std={std['mahalanobis_id_std']:.4f}), "
                f"{method['secondary_feature']}=({std['secondary_id_mean']:.4f}, std={std['secondary_id_std']:.4f})"
            )
        lines.append(f"    Locked Threshold:  {method['threshold']:.6f} (reject if score > threshold)")
        lines.append(
            f"    Calibration Perf:  ID Retention={m['id_retention_rate']:.2%}, "
            f"ID False Reject={m['id_false_rejection_rate']:.2%}, "
            f"OOD Rejection={m['ood_rejection_rate']:.2%}, "
            f"OOD False Accept={m['ood_false_acceptance_rate']:.2%}, "
            f"AUROC={m['auroc']:.4f}, AUPR={m['aupr']:.4f}"
        )
        lines.append("")

    return "\n".join(lines)


def run_threshold_calibration(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    ood_cal_manifest: Path = DEFAULT_OOD_CAL_MANIFEST,
    ood_eval_manifest: Path | None = DEFAULT_OOD_EVAL_MANIFEST,
    ood_preds_csv: Path = DEFAULT_OOD_PREDS_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_id_retention: float = TARGET_ID_RETENTION,
    expected_best_epoch: int | None = 29,
) -> dict[str, Any]:
    """Calibrate and lock the three OOD detection rules without touching evaluation splits."""
    head, ckpt = load_trained_head_checkpoint(Path(checkpoint_path))
    if expected_best_epoch is not None and int(ckpt.get("best_epoch", -1)) != expected_best_epoch:
        raise ValueError(f"Expected best_epoch={expected_best_epoch}, got {ckpt.get('best_epoch')}.")

    cache_root = Path(cache_dir)
    train_pt = cache_root / "train_features.pt"
    val_pt = cache_root / "validation_features.pt"
    train_bundle = load_cached_split(train_pt, expected_split="train")
    val_bundle = load_cached_split(val_pt, expected_split="validation")

    feature_ref = fit_training_feature_reference(
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        cov_reg=COV_REG,
    )
    val_scored = score_validation_id_split(
        val_features=val_bundle["features"],
        head=head,
        feature_ref=feature_ref,
    )

    ood_cal_scores, ood_cal_rows = load_ood_calibration_scores(
        ood_cal_manifest=Path(ood_cal_manifest),
        ood_eval_manifest=Path(ood_eval_manifest) if ood_eval_manifest else None,
        ood_preds_csv=Path(ood_preds_csv),
    )

    id_mahal = val_scored["min_mahal_dist"].astype(np.float64)
    id_entropy = val_scored["entropy"].astype(np.float64)
    id_energy = val_scored["energy"].astype(np.float64)

    ood_mahal = ood_cal_scores["min_mahal_dist"]
    ood_entropy = ood_cal_scores["entropy"]
    ood_energy = ood_cal_scores["energy"]

    m1 = calibrate_single_score_method(
        method_key="mahalanobis_only",
        display_name="Mahalanobis Distance Alone",
        id_scores=id_mahal,
        ood_scores=ood_mahal,
        target_id_retention=target_id_retention,
    )
    m2 = calibrate_combined_method(
        method_key="mahalanobis_plus_entropy",
        display_name="Mahalanobis + Predictive Entropy",
        secondary_key="entropy",
        id_mahal=id_mahal,
        ood_mahal=ood_mahal,
        id_sec=id_entropy,
        ood_sec=ood_entropy,
        target_id_retention=target_id_retention,
    )
    m3 = calibrate_combined_method(
        method_key="mahalanobis_plus_energy",
        display_name="Mahalanobis + Energy Score",
        secondary_key="energy",
        id_mahal=id_mahal,
        ood_mahal=ood_mahal,
        id_sec=id_energy,
        ood_sec=ood_energy,
        target_id_retention=target_id_retention,
    )

    # Strip full grid search array from JSON lock payload for cleanliness; keep summary in report
    locked_methods = {}
    for m in (m1, m2, m3):
        clean_m = {k: v for k, v in m.items() if k != "grid_search_summary"}
        locked_methods[m["method_key"]] = clean_m

    ood_cal_counts = dict(sorted(Counter(r["true_ood_category"] for r in ood_cal_rows).items()))
    payload = {
        "schema_version": "1.0",
        "random_state": RANDOM_STATE,
        "target_id_retention": target_id_retention,
        "cov_regularization": COV_REG,
        "checkpoint": {
            "path": str(Path(checkpoint_path)),
            "sha256": _sha256_file(Path(checkpoint_path)),
            "best_epoch": int(ckpt.get("best_epoch", 29)),
        },
        "calibration_datasets": {
            "train_features_path": str(train_pt),
            "train_features_sha256": _sha256_file(train_pt),
            "train_count": int(train_bundle["features"].shape[0]),
            "val_features_path": str(val_pt),
            "val_features_sha256": _sha256_file(val_pt),
            "val_count": int(val_bundle["features"].shape[0]),
            "ood_calibration_manifest": str(ood_cal_manifest),
            "ood_calibration_count": len(ood_cal_rows),
            "ood_calibration_category_counts": ood_cal_counts,
        },
        "methods": locked_methods,
    }

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    locked_json_path = out_root / "locked_thresholds.json"
    cal_report_path = out_root / "threshold_calibration_report.txt"

    locked_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cal_report_path.write_text(format_calibration_report(payload), encoding="utf-8")

    return {
        "locked_config": payload,
        "locked_thresholds_json": locked_json_path,
        "calibration_report_txt": cal_report_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 5 Step 2): Calibrate and lock OOD rejection thresholds."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--ood-cal-manifest", type=Path, default=DEFAULT_OOD_CAL_MANIFEST)
    parser.add_argument("--ood-eval-manifest", type=Path, default=DEFAULT_OOD_EVAL_MANIFEST)
    parser.add_argument("--ood-preds-csv", type=Path, default=DEFAULT_OOD_PREDS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_threshold_calibration(
        checkpoint_path=args.checkpoint,
        cache_dir=args.cache_dir,
        ood_cal_manifest=args.ood_cal_manifest,
        ood_eval_manifest=args.ood_eval_manifest,
        ood_preds_csv=args.ood_preds_csv,
        output_dir=args.output_dir,
    )
    print(result["calibration_report_txt"].read_text(encoding="utf-8"))
    print(f"locked_thresholds_json: {result['locked_thresholds_json']}")
    print(f"threshold_calibration_report_txt: {result['calibration_report_txt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
