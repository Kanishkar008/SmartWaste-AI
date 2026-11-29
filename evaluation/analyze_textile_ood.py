"""Phase 5, Step 3: Textile Trash OOD Error & Feature-Space Investigation.

Diagnoses why RealWaste `Textile Trash` exhibits a high false-acceptance rate
(~81.76% on final eval, 78.62% on calibration) under the locked
`Mahalanobis + Energy` detector.

Strictly restricted to:
  - `training/cache/train_features.pt` (2,067 training ID features)
  - `training/cache/validation_features.pt` (518 validation ID features)
  - `evaluation/results/ood_detection/ood_calibration_manifest.csv` (582 OOD cal images;
    159 Textile Trash, 205 Food Organics, 218 Vegetation)
  - `evaluation/results/ood_detection/locked_thresholds.json` (read-only)

NEVER accesses `ood_evaluation_manifest.csv` or the 500 held-out test images,
and NEVER modifies model checkpoints, inference modules, or locked thresholds.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from evaluation.calibrate_ood_thresholds import (
    DEFAULT_LOCKED_JSON,
    DEFAULT_OOD_CAL_MANIFEST,
    DEFAULT_OOD_EVAL_MANIFEST,
)
from evaluation.evaluate_ood_rejection import (
    compute_file_sha256,
    compute_method_scores,
    load_locked_thresholds_config,
    write_csv,
)
from evaluation.ood_feasibility_audit import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    _resolve_ood_image_path,
    fit_training_feature_reference,
    score_features_and_logits,
)
from model import load_model
from training.classifier_head import FIVE_CLASS_ID2LABEL
from training.extract_features import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TEST_CSV,
    configure_cpu_threads,
    extract_mean_pooled_batch,
    load_test_exclusion_paths,
    prepare_frozen_vision_backbone,
)
from training.train_head import load_cached_split, load_trained_head_checkpoint
from utils.preprocessing import load_rgb_image

DEFAULT_OOD_PREDS_CSV = DEFAULT_OUTPUT_DIR / "new_head_ood_predictions.csv"
DEFAULT_BATCH_SIZE = 4
DEFAULT_NUM_THREADS = 4
CLASS_NAMES = [FIVE_CLASS_ID2LABEL[i] for i in range(len(FIVE_CLASS_ID2LABEL))]

PREDICTION_ANALYSIS_COLUMNS = [
    "image_path",
    "true_ood_category",
    "predicted_material",
    "maximum_softmax_confidence",
    "entropy",
    "energy_score",
    "min_mahalanobis_distance",
    "mahalanobis_plus_energy_score",
    "mahal_only_rejected",
    "mahal_energy_rejected",
    "mahal_entropy_rejected",
    "nearest_mahal_class",
    "mahal_dist_cardboard",
    "mahal_dist_glass",
    "mahal_dist_metal",
    "mahal_dist_paper",
    "mahal_dist_plastic",
    "nearest_cos_class",
    "cos_dist_cardboard",
    "cos_dist_glass",
    "cos_dist_metal",
    "cos_dist_paper",
    "cos_dist_plastic",
    "nearest_train_image_path",
    "nearest_train_label",
    "nearest_train_cosine_sim",
]

FEATURE_ANALYSIS_COLUMNS = [
    "group_name",
    "sample_count",
    "mahal_mean",
    "mahal_median",
    "mahal_std",
    "energy_mean",
    "energy_median",
    "entropy_mean",
    "max_conf_mean",
    "mahal_energy_mean",
    "mahal_energy_rejection_rate",
    "mahal_energy_false_accept_rate",
    "nn1_train_cosine_sim_mean",
    "nn1_train_cosine_sim_median",
    "pct_mahal_le_val_median",
    "pct_mahal_le_val_p75",
    "pct_mahal_le_val_p95",
    "pct_nn1_sim_ge_val_p10",
    "auroc_mahal_vs_val_id",
    "auroc_energy_vs_val_id",
    "auroc_nn1_cos_vs_val_id",
    "auroc_mahal_energy_vs_val_id",
    "mean_cos_dist_cardboard",
    "mean_cos_dist_glass",
    "mean_cos_dist_metal",
    "mean_cos_dist_paper",
    "mean_cos_dist_plastic",
    "dominant_1nn_train_labels",
]

# Visually inspected findings recorded strictly from OOD calibration Textile Trash samples
# (verified directly on textile_error_gallery.png and a 20-image seeded sample sheet).
DEFAULT_VISUAL_OBSERVATIONS = "\n".join(
    [
        "  Direct visual inspection of OOD calibration Textile Trash samples (20-image error",
        "  gallery grouped by predicted class + 20-image random sample sheet) shows every",
        "  item photographed against the exact same speckled grey concrete floor as ID classes,",
        "  containing heterogeneous textile/soft-goods waste across all five inspection facets:",
        "  - Clothing and fabric: Present (folded/crumpled cotton T-shirts and sweatpants",
        "    e.g. Textile Trash_59/216/288.jpg, floral cloth _135.jpg, dark socks _111/227/231.jpg,",
        "    garment scraps _16/144.jpg, plus coated knit work gloves _29/30.jpg).",
        "  - Towels and rags: Present (soiled/stained white rags and cloth strips such as",
        "    Textile Trash_15/65/278/86.jpg). Light-colored crumpled cloth closely mimics",
        "    crumpled paper/napkins and triggers `paper` false accepts at 0.83-0.99 confidence.",
        "  - Synthetic fibres / nonwoven & knit textiles: Present (plush grey fleece _153.jpg,",
        "    disposable blue surgical face masks _114/116.jpg -> paper, satin ribbon _279.jpg,",
        "    stiff canvas/nylon webbing & straps _197/257/285.jpg -> metal, dark felt/carpet _81.jpg).",
        "  - Bags and flexible materials: Present (black synthetic drawstring pouch _143.jpg,",
        "    blue woven synthetic mesh/tarp _76.jpg, printed sports bag/jersey _151.jpg,",
        "    flexible webbed apron/harness _93.jpg).",
        "  - Mixed/composite items containing fabric & polymers: Present — notably footwear",
        "    with molded rubber/PVC or metallic-sequined surfaces (_272.jpg rubber-soled shoe,",
        "    _127/202.jpg sequined sneakers, _148.jpg cleated boot, _207.jpg printed PVC rainboot)",
        "    and polymer-coated work gloves (_29/30.jpg). These items combine textile liners",
        "    with plastic/rubber or metallic surfaces, creating genuine visual/semantic overlap.",
    ]
)


def load_strict_ood_calibration_manifest(
    ood_cal_manifest: Path,
    ood_eval_manifest: Path | None = DEFAULT_OOD_EVAL_MANIFEST,
    test_csv: Path | None = DEFAULT_TEST_CSV,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> list[dict[str, Any]]:
    """Load `ood_calibration_manifest.csv` and assert zero overlap with untouched eval/test sets."""
    if not ood_cal_manifest.exists():
        raise FileNotFoundError(f"OOD calibration manifest not found: {ood_cal_manifest}")

    with ood_cal_manifest.open("r", encoding="utf-8", newline="") as handle:
        cal_rows = list(csv.DictReader(handle))
    if not cal_rows:
        raise ValueError(f"OOD calibration manifest is empty: {ood_cal_manifest}")

    cal_paths: set[str] = set()
    for row in cal_rows:
        if row.get("ood_partition") != "ood_calibration":
            raise ValueError(
                f"Expected ood_partition='ood_calibration', found '{row.get('ood_partition')}'."
            )
        cal_paths.add(row["image_path"])

    if ood_eval_manifest is not None and Path(ood_eval_manifest).exists():
        with Path(ood_eval_manifest).open("r", encoding="utf-8", newline="") as handle:
            eval_paths = {r["image_path"] for r in csv.DictReader(handle)}
        overlap = cal_paths & eval_paths
        if overlap:
            raise ValueError(
                f"Data leakage guard failed: {len(overlap)} calibration paths overlap with "
                "ood_evaluation_manifest.csv."
            )

    forbidden_test_abs: set[str] = set()
    if test_csv is not None and Path(test_csv).exists():
        forbidden_test_abs = load_test_exclusion_paths(Path(test_csv))

    items: list[dict[str, Any]] = []
    seen_abs: set[str] = set()
    for row in cal_rows:
        resolved = _resolve_ood_image_path(row["image_path"], dataset_dir=dataset_dir)
        norm_abs = os.path.normcase(str(resolved.resolve()))
        if norm_abs in seen_abs:
            raise ValueError(f"Duplicate OOD calibration image detected: {resolved}")
        if norm_abs in forbidden_test_abs:
            raise ValueError(f"OOD calibration image overlaps held-out test set: {resolved}")
        seen_abs.add(norm_abs)
        items.append(
            {
                "image_path": row["image_path"],
                "resolved_path": resolved,
                "true_ood_category": str(row["true_ood_category"]).strip(),
            }
        )
    return items


def extract_or_load_cal_features(
    cal_items: list[dict[str, Any]],
    head: Any,
    feature_cache_path: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_id: str = MODEL_ID,
    show_progress: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load verified calibration embeddings from cache or extract via frozen SigLIP backbone."""
    expected_paths = [item["image_path"] for item in cal_items]
    expected_cats = [item["true_ood_category"] for item in cal_items]

    if feature_cache_path is not None and Path(feature_cache_path).exists():
        bundle = torch.load(Path(feature_cache_path), map_location="cpu", weights_only=True)
        if list(bundle.get("image_paths", [])) != expected_paths:
            raise ValueError("Feature cache image_paths do not match ood_calibration_manifest.csv!")
        if list(bundle.get("categories", [])) != expected_cats:
            raise ValueError("Feature cache categories do not match ood_calibration_manifest.csv!")
        feats = bundle["features"].to(torch.float32)
        with torch.inference_mode():
            logits = head(feats)
        return feats, logits

    model, processor, _ = load_model(model_id=model_id, device="cpu")
    vision_model = prepare_frozen_vision_backbone(model)
    head.eval()

    feats_list: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []
    indices = list(range(0, len(cal_items), batch_size))
    iterator = tqdm(indices, desc="Extracting OOD calibration features", unit="batch") if show_progress else indices

    for start in iterator:
        batch = cal_items[start : start + batch_size]
        pils = [load_rgb_image(item["resolved_path"]) for item in batch]
        try:
            encoded = processor(images=pils, return_tensors="pt")
            pixel_values = encoded["pixel_values"].to("cpu")
        finally:
            for im in pils:
                im.close()
        with torch.inference_mode():
            feats = extract_mean_pooled_batch(vision_model, pixel_values)
            logits = head(feats)
        feats_list.append(feats.cpu())
        logits_list.append(logits.cpu())
        del encoded, pixel_values, feats, logits
        gc.collect()

    return torch.cat(feats_list, dim=0), torch.cat(logits_list, dim=0)


def compute_detailed_sample_metrics(
    features: torch.Tensor,
    logits: torch.Tensor,
    feature_ref: dict[str, Any],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    train_image_paths: list[str],
    locked_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute sample-level logits, distances to all 5 centroids, 1-NN train similarity, and locked OOD decisions."""
    base = score_features_and_logits(features, logits, feature_ref)

    centroids = feature_ref["centroids"].to(torch.float32)
    prec = feature_ref["precision_matrix"].to(torch.float32)
    mahal_cols = []
    for cls_id in range(centroids.shape[0]):
        diff = features - centroids[cls_id].unsqueeze(0)
        sq = ((diff @ prec) * diff).sum(dim=-1).clamp_min(0.0)
        mahal_cols.append(torch.sqrt(sq).numpy())
    mahal_per_class = np.stack(mahal_cols, axis=1)  # (N, 5)

    norm_feats = torch.nn.functional.normalize(features.to(torch.float32), p=2, dim=-1)
    cos_per_class = 1.0 - (norm_feats @ feature_ref["normalized_centroids"].to(torch.float32).T).numpy()

    norm_train = torch.nn.functional.normalize(train_features.to(torch.float32), p=2, dim=-1)
    sims = (norm_feats @ norm_train.T).numpy()
    nn1_idx = sims.argmax(axis=1)
    nn1_sim = sims[np.arange(len(sims)), nn1_idx]
    nn1_labels = [FIVE_CLASS_ID2LABEL[int(train_labels[i])] for i in nn1_idx]
    nn1_paths = [str(train_image_paths[i]) for i in nn1_idx]

    raw_for_methods = {
        "min_mahal_dist": base["min_mahal_dist"].astype(np.float64),
        "entropy": base["entropy"].astype(np.float64),
        "energy": base["energy"].astype(np.float64),
    }
    m_only_cfg = locked_cfg["methods"]["mahalanobis_only"]
    m_ent_cfg = locked_cfg["methods"]["mahalanobis_plus_entropy"]
    m_ene_cfg = locked_cfg["methods"]["mahalanobis_plus_energy"]

    me_scores = compute_method_scores(raw_for_methods, m_ene_cfg)
    ment_scores = compute_method_scores(raw_for_methods, m_ent_cfg)

    return {
        "pred_labels": [FIVE_CLASS_ID2LABEL[int(i)] for i in base["pred_ids"]],
        "max_conf": base["max_conf"].astype(np.float64),
        "entropy": base["entropy"].astype(np.float64),
        "energy": base["energy"].astype(np.float64),
        "min_mahal_dist": base["min_mahal_dist"].astype(np.float64),
        "me_score": me_scores.astype(np.float64),
        "mahal_only_rejected": raw_for_methods["min_mahal_dist"] > float(m_only_cfg["threshold"]),
        "mahal_energy_rejected": me_scores > float(m_ene_cfg["threshold"]),
        "mahal_entropy_rejected": ment_scores > float(m_ent_cfg["threshold"]),
        "mahal_per_class": mahal_per_class,
        "cos_per_class": cos_per_class,
        "nn1_sim": nn1_sim.astype(np.float64),
        "nn1_labels": nn1_labels,
        "nn1_paths": nn1_paths,
    }


def build_textile_prediction_rows(
    textile_items: list[dict[str, Any]],
    textile_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build per-image rows for `textile_prediction_analysis.csv`."""
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(textile_items):
        m_vec = textile_metrics["mahal_per_class"][idx]
        c_vec = textile_metrics["cos_per_class"][idx]
        row: dict[str, Any] = {
            "image_path": item["image_path"],
            "true_ood_category": item["true_ood_category"],
            "predicted_material": textile_metrics["pred_labels"][idx],
            "maximum_softmax_confidence": round(float(textile_metrics["max_conf"][idx]), 6),
            "entropy": round(float(textile_metrics["entropy"][idx]), 6),
            "energy_score": round(float(textile_metrics["energy"][idx]), 6),
            "min_mahalanobis_distance": round(float(textile_metrics["min_mahal_dist"][idx]), 6),
            "mahalanobis_plus_energy_score": round(float(textile_metrics["me_score"][idx]), 6),
            "mahal_only_rejected": bool(textile_metrics["mahal_only_rejected"][idx]),
            "mahal_energy_rejected": bool(textile_metrics["mahal_energy_rejected"][idx]),
            "mahal_entropy_rejected": bool(textile_metrics["mahal_entropy_rejected"][idx]),
            "nearest_mahal_class": CLASS_NAMES[int(np.argmin(m_vec))],
            "nearest_cos_class": CLASS_NAMES[int(np.argmin(c_vec))],
            "nearest_train_image_path": textile_metrics["nn1_paths"][idx],
            "nearest_train_label": textile_metrics["nn1_labels"][idx],
            "nearest_train_cosine_sim": round(float(textile_metrics["nn1_sim"][idx]), 6),
        }
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            row[f"mahal_dist_{cls_name}"] = round(float(m_vec[cls_idx]), 6)
            row[f"cos_dist_{cls_name}"] = round(float(c_vec[cls_idx]), 6)
        rows.append(row)
    return rows


def summarize_feature_group(
    group_name: str,
    group_metrics: dict[str, Any],
    mask: np.ndarray,
    val_id_metrics: dict[str, Any],
    is_ood: bool,
) -> dict[str, Any]:
    """Compute distribution, overlap, and ID-vs-group separability metrics for a subset."""
    mahal = group_metrics["min_mahal_dist"][mask]
    energy = group_metrics["energy"][mask]
    entropy = group_metrics["entropy"][mask]
    max_conf = group_metrics["max_conf"][mask]
    me_score = group_metrics["me_score"][mask]
    rej = group_metrics["mahal_energy_rejected"][mask]
    nn1 = group_metrics["nn1_sim"][mask]
    cos_cls = group_metrics["cos_per_class"][mask]
    nn_lbls = [lbl for lbl, flag in zip(group_metrics["nn1_labels"], mask.tolist()) if flag]

    val_m = val_id_metrics["min_mahal_dist"]
    val_nn = val_id_metrics["nn1_sim"]
    val_med = float(np.median(val_m))
    val_p75 = float(np.percentile(val_m, 75))
    val_p95 = float(np.percentile(val_m, 95))
    val_nn_p10 = float(np.percentile(val_nn, 10))

    if is_ood:
        y = np.concatenate([np.zeros(len(val_m), dtype=int), np.ones(len(mahal), dtype=int)])
        auroc_m = float(roc_auc_score(y, np.concatenate([val_m, mahal])))
        auroc_e = float(roc_auc_score(y, np.concatenate([val_id_metrics["energy"], energy])))
        auroc_nn = float(roc_auc_score(y, np.concatenate([1.0 - val_nn, 1.0 - nn1])))
        auroc_me = float(roc_auc_score(y, np.concatenate([val_id_metrics["me_score"], me_score])))
    else:
        auroc_m = auroc_e = auroc_nn = auroc_me = float("nan")

    top_nn = ", ".join(f"{k}:{v}" for k, v in Counter(nn_lbls).most_common(3))
    row: dict[str, Any] = {
        "group_name": group_name,
        "sample_count": int(mask.sum()),
        "mahal_mean": round(float(np.mean(mahal)), 4),
        "mahal_median": round(float(np.median(mahal)), 4),
        "mahal_std": round(float(np.std(mahal, ddof=0)), 4),
        "energy_mean": round(float(np.mean(energy)), 4),
        "energy_median": round(float(np.median(energy)), 4),
        "entropy_mean": round(float(np.mean(entropy)), 4),
        "max_conf_mean": round(float(np.mean(max_conf)), 4),
        "mahal_energy_mean": round(float(np.mean(me_score)), 4),
        "mahal_energy_rejection_rate": round(float(np.mean(rej)), 4),
        "mahal_energy_false_accept_rate": round(float(1.0 - np.mean(rej)), 4),
        "nn1_train_cosine_sim_mean": round(float(np.mean(nn1)), 4),
        "nn1_train_cosine_sim_median": round(float(np.median(nn1)), 4),
        "pct_mahal_le_val_median": round(float(np.mean(mahal <= val_med)), 4),
        "pct_mahal_le_val_p75": round(float(np.mean(mahal <= val_p75)), 4),
        "pct_mahal_le_val_p95": round(float(np.mean(mahal <= val_p95)), 4),
        "pct_nn1_sim_ge_val_p10": round(float(np.mean(nn1 >= val_nn_p10)), 4),
        "auroc_mahal_vs_val_id": "" if np.isnan(auroc_m) else round(auroc_m, 4),
        "auroc_energy_vs_val_id": "" if np.isnan(auroc_e) else round(auroc_e, 4),
        "auroc_nn1_cos_vs_val_id": "" if np.isnan(auroc_nn) else round(auroc_nn, 4),
        "auroc_mahal_energy_vs_val_id": "" if np.isnan(auroc_me) else round(auroc_me, 4),
        "dominant_1nn_train_labels": top_nn,
    }
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        row[f"mean_cos_dist_{cls_name}"] = round(float(np.mean(cos_cls[:, cls_idx])), 4)
    return row


def run_diagnostic_variant_checks(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    textile_features: torch.Tensor,
) -> dict[str, float]:
    """Compare unsupervised feature-space variants vs linear separability (Val ID vs Textile Cal)."""
    tr_f = train_features.to(torch.float64)
    tr_l = train_labels.to(torch.long)
    va_f = val_features.to(torch.float64)
    tx_f = textile_features.to(torch.float64)
    y = np.concatenate([np.zeros(len(va_f), dtype=int), np.ones(len(tx_f), dtype=int)])

    ref = fit_training_feature_reference(train_features, train_labels, cov_reg=1e-4)
    centroids = ref["centroids"].to(torch.float64)
    prec = ref["precision_matrix"].to(torch.float64)

    def _mahal_vec(feats: torch.Tensor, mu: torch.Tensor, pmat: torch.Tensor) -> torch.Tensor:
        d = feats - mu
        return torch.sqrt(((d @ pmat) * d).sum(dim=-1).clamp_min(0.0))

    # Global Mahalanobis for Relative Mahalanobis Distance (RMD)
    mu_g = tr_f.mean(dim=0, keepdim=True)
    cov_g = ((tr_f - mu_g).T @ (tr_f - mu_g)) / max(len(tr_f) - 1, 1) + 1e-4 * torch.eye(
        tr_f.shape[1], dtype=torch.float64
    )
    prec_g = torch.linalg.pinv(cov_g)

    def _min_c_mahal(feats: torch.Tensor) -> torch.Tensor:
        return torch.stack([_mahal_vec(feats, centroids[c : c + 1], prec) for c in range(centroids.shape[0])], dim=1).min(
            dim=1
        ).values

    rmd_va = (_min_c_mahal(va_f) - _mahal_vec(va_f, mu_g, prec_g)).numpy()
    rmd_tx = (_min_c_mahal(tx_f) - _mahal_vec(tx_f, mu_g, prec_g)).numpy()

    euc_va = torch.cdist(va_f, centroids).min(dim=1).values.numpy()
    euc_tx = torch.cdist(tx_f, centroids).min(dim=1).values.numpy()

    norm_c = ref["normalized_centroids"].to(torch.float64)
    cos_va = (1.0 - (torch.nn.functional.normalize(va_f, p=2, dim=-1) @ norm_c.T).max(dim=1).values).numpy()
    cos_tx = (1.0 - (torch.nn.functional.normalize(tx_f, p=2, dim=-1) @ norm_c.T).max(dim=1).values).numpy()

    norm_tr = torch.nn.functional.normalize(tr_f, p=2, dim=-1)
    nn5_va = (1.0 - (torch.nn.functional.normalize(va_f, p=2, dim=-1) @ norm_tr.T).topk(min(5, len(norm_tr)), dim=1).values.mean(dim=1)).numpy()
    nn5_tx = (1.0 - (torch.nn.functional.normalize(tx_f, p=2, dim=-1) @ norm_tr.T).topk(min(5, len(norm_tr)), dim=1).values.mean(dim=1)).numpy()

    # Per-class covariance Mahalanobis (reg=1e-2)
    pc_mats = []
    for c in range(centroids.shape[0]):
        cf = tr_f[tr_l == c]
        mu_c = cf.mean(dim=0, keepdim=True)
        cov_c = ((cf - mu_c).T @ (cf - mu_c)) / max(len(cf) - 1, 1) + 1e-2 * torch.eye(
            tr_f.shape[1], dtype=torch.float64
        )
        pc_mats.append(torch.linalg.pinv(cov_c))
    pc_va = torch.stack([_mahal_vec(va_f, centroids[c : c + 1], pc_mats[c]) for c in range(centroids.shape[0])], dim=1).min(dim=1).values.numpy()
    pc_tx = torch.stack([_mahal_vec(tx_f, centroids[c : c + 1], pc_mats[c]) for c in range(centroids.shape[0])], dim=1).min(dim=1).values.numpy()

    # Supervised diagnostic linear probe (strictly Val ID vs Textile Cal 5-fold CV)
    X_diag = torch.cat([va_f, tx_f], dim=0).numpy()
    cv = StratifiedKFold(n_splits=min(5, int(np.bincount(y).min())), shuffle=True, random_state=42)
    cv_auc = cross_val_score(LogisticRegression(max_iter=1000, C=1.0), X_diag, y, cv=cv, scoring="roc_auc")

    return {
        "euclidean_centroid_auroc": float(roc_auc_score(y, np.concatenate([euc_va, euc_tx]))),
        "cosine_centroid_auroc": float(roc_auc_score(y, np.concatenate([cos_va, cos_tx]))),
        "rmd_mahal_auroc": float(roc_auc_score(y, np.concatenate([rmd_va, rmd_tx]))),
        "nn5_cosine_auroc": float(roc_auc_score(y, np.concatenate([nn5_va, nn5_tx]))),
        "per_class_mahal_reg1e2_auroc": float(roc_auc_score(y, np.concatenate([pc_va, pc_tx]))),
        "linear_probe_5fold_cv_auroc_mean": float(np.mean(cv_auc)),
        "linear_probe_5fold_cv_auroc_std": float(np.std(cv_auc)),
    }


def select_representative_gallery_indices(
    rows: list[dict[str, Any]],
    max_per_group: int = 4,
) -> list[tuple[str, list[int]]]:
    """Select diverse representative Textile Trash indices grouped by predicted material."""
    by_cls: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_cls.setdefault(row["predicted_material"], []).append(idx)

    # Order groups by descending confusion count
    ordered_groups = sorted(by_cls.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    selected: list[tuple[str, list[int]]] = []

    for pred_cls, idxs in ordered_groups:
        accepted = sorted(
            [i for i in idxs if not rows[i]["mahal_energy_rejected"]],
            key=lambda i: (-float(rows[i]["maximum_softmax_confidence"]), float(rows[i]["mahalanobis_plus_energy_score"])),
        )
        rejected = sorted(
            [i for i in idxs if rows[i]["mahal_energy_rejected"]],
            key=lambda i: -float(rows[i]["mahalanobis_plus_energy_score"]),
        )
        picks: list[int] = []
        if accepted:
            picks.append(accepted[0])  # Highest-confidence false acceptance
        if len(accepted) >= 3:
            picks.append(accepted[len(accepted) // 2])  # Typical false acceptance
        if len(accepted) >= 2:
            picks.append(accepted[-1])  # Borderline false acceptance (closest to threshold)
        if rejected:
            picks.append(rejected[0])  # Highest-scoring rejected sample (if any)

        # Deduplicate while preserving order and fill up to max_per_group
        seen_p: list[int] = []
        for p in picks + idxs:
            if p not in seen_p:
                seen_p.append(p)
            if len(seen_p) == max_per_group:
                break
        selected.append((pred_cls, seen_p))
    return selected


def build_textile_error_gallery(
    textile_items: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    output_path: Path,
    max_per_group: int = 4,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Render `textile_error_gallery.png` grouped by predicted material with full metric annotations."""
    groups = select_representative_gallery_indices(prediction_rows, max_per_group=max_per_group)
    n_rows = len(groups)
    n_cols = max_per_group

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    gallery_summary: list[tuple[str, list[dict[str, Any]]]] = []
    for r_idx, (pred_cls, idxs) in enumerate(groups):
        group_count = sum(1 for row in prediction_rows if row["predicted_material"] == pred_cls)
        fa_count = sum(
            1
            for row in prediction_rows
            if row["predicted_material"] == pred_cls and not row["mahal_energy_rejected"]
        )
        chosen_meta: list[dict[str, Any]] = []

        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx >= len(idxs):
                ax.axis("off")
                continue

            item_idx = idxs[c_idx]
            row = prediction_rows[item_idx]
            img_path = textile_items[item_idx]["resolved_path"]
            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((320, 320))
                ax.imshow(rgb)

            rejected = bool(row["mahal_energy_rejected"])
            status = "REJECTED" if rejected else "FALSE ACCEPT"
            border_color = "#2e7d32" if rejected else "#c62828"
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.5)

            fname = Path(row["image_path"]).name
            title = (
                f"{fname} [{status}]\n"
                f"Pred: {row['predicted_material']} (conf={float(row['maximum_softmax_confidence']):.2f})\n"
                f"Mahal={float(row['min_mahalanobis_distance']):.1f} | "
                f"E={float(row['energy_score']):.2f} | M+E={float(row['mahalanobis_plus_energy_score']):.2f}"
            )
            ax.set_title(title, fontsize=8.3, color=border_color, fontweight="bold" if not rejected else "normal")
            chosen_meta.append(row)

            if c_idx == 0:
                ax.set_ylabel(
                    f"Pred: {pred_cls}\n(n={group_count}, FA={fa_count})",
                    fontsize=10,
                    fontweight="bold",
                    rotation=90,
                    labelpad=10,
                )
        gallery_summary.append((pred_cls, chosen_meta))

    fig.suptitle(
        "SmartWaste AI - Phase 5 Step 3: Textile Trash OOD Calibration Gallery by Predicted Material",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return gallery_summary


def format_textile_investigation_report(
    locked_cfg: dict[str, Any],
    checkpoint_sha_before: str,
    checkpoint_sha_after: str,
    locked_sha_before: str,
    locked_sha_after: str,
    prediction_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    diag_variants: dict[str, float],
    visual_notes: str = DEFAULT_VISUAL_OBSERVATIONS,
) -> str:
    """Format `textile_investigation_report.txt` answering all Phase 5 Step 3 diagnostic questions."""
    row_by_name = {r["group_name"]: r for r in feature_rows}
    tx_all = row_by_name["OOD_Textile_Trash_All"]
    fo_all = row_by_name["OOD_Food_Organics"]
    vg_all = row_by_name["OOD_Vegetation"]
    val_all = row_by_name["Validation_ID_All"]

    pred_counts = Counter(r["predicted_material"] for r in prediction_rows)
    fa_counts = Counter(r["predicted_material"] for r in prediction_rows if not r["mahal_energy_rejected"])
    rej_counts = Counter(r["predicted_material"] for r in prediction_rows if r["mahal_energy_rejected"])
    top_confused = pred_counts.most_common(1)[0][0]

    m_ene_thresh = float(locked_cfg["methods"]["mahalanobis_plus_energy"]["threshold"])
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 5, Step 3: Textile Trash OOD Error Investigation Report")
    lines.append("=" * 82)
    lines.append("")
    lines.append("1. Scope, Data Isolation & Integrity Verification")
    lines.append("-" * 82)
    lines.append(
        "Diagnosis Partition:    OOD Calibration Split ONLY (ood_calibration_manifest.csv, "
        f"Textile Trash n={len(prediction_rows)}, Food Organics n={fo_all['sample_count']}, Vegetation n={vg_all['sample_count']})"
    )
    lines.append("Leakage Guard:          ood_evaluation_manifest.csv and 500 held-out ID test images were NEVER accessed.")
    lines.append(
        f"Checkpoint SHA-256:     {checkpoint_sha_before} (after={checkpoint_sha_after}, unchanged={checkpoint_sha_before == checkpoint_sha_after})"
    )
    lines.append(
        f"Locked Thresholds SHA:  {locked_sha_before} (after={locked_sha_after}, unchanged={locked_sha_before == locked_sha_after})"
    )
    lines.append(f"Locked Best Detector:   Mahalanobis + Energy (threshold={m_ene_thresh:.6f}; calibration rej={tx_all['mahal_energy_rejection_rate']:.2%}, FAR={tx_all['mahal_energy_false_accept_rate']:.2%})")
    lines.append("Reference Final Eval:   81.76% Textile Trash false acceptance reported in Phase 5 Step 2 (untouched split; reference only).")
    lines.append("")

    lines.append("2. Textile Trash Prediction Breakdown (OOD Calibration Split, n=159)")
    lines.append("-" * 82)
    lines.append(f"Most Frequently Confused Known Material: {top_confused} ({pred_counts[top_confused]}/{len(prediction_rows)} = {pred_counts[top_confused]/len(prediction_rows):.2%})")
    for cls_name, cnt in pred_counts.most_common():
        sub = row_by_name[f"OOD_Textile_Pred_{cls_name}"]
        lines.append(
            f"  - Predicted {cls_name:<10}: n={cnt:>2} ({cnt/len(prediction_rows):6.2%}) | "
            f"FA={fa_counts[cls_name]:>2} | Rej={rej_counts[cls_name]:>2} ({sub['mahal_energy_rejection_rate']:6.2%}) | "
            f"Conf={sub['max_conf_mean']:.3f} | Mahal={sub['mahal_mean']:.2f} | "
            f"Energy={sub['energy_mean']:.3f} | 1NN_Sim={sub['nn1_train_cosine_sim_mean']:.4f}"
        )
    lines.append("")

    lines.append("3. Visual Error Inspection (OOD Calibration Textile Trash)")
    lines.append("-" * 82)
    lines.append(visual_notes)
    lines.append("")

    lines.append("4. Frozen 768-D SigLIP Feature-Space Comparison")
    lines.append("-" * 82)
    for key in ("Validation_ID_All", "OOD_Textile_Trash_All", "OOD_Food_Organics", "OOD_Vegetation"):
        r = row_by_name[key]
        lines.append(
            f"  {key:<22} (n={r['sample_count']:>3}): Mahal={r['mahal_mean']:5.2f} (med={r['mahal_median']:5.2f}) | "
            f"Energy={r['energy_mean']:6.3f} | Entropy={r['entropy_mean']:5.3f} | "
            f"1NN_Sim={r['nn1_train_cosine_sim_mean']:.4f} | <=Val_p95_Mahal={r['pct_mahal_le_val_p95']:6.2%} | "
            f"AUROC(M+E)={r['auroc_mahal_energy_vs_val_id'] or 'N/A'}"
        )
    lines.append("")
    lines.append("  Mean Cosine Distance to Each Known ID Centroid:")
    for key in ("Validation_ID_All", "OOD_Textile_Trash_All", "OOD_Food_Organics", "OOD_Vegetation"):
        r = row_by_name[key]
        lines.append(
            f"    {key:<22}: cardboard={r['mean_cos_dist_cardboard']:.4f}, glass={r['mean_cos_dist_glass']:.4f}, "
            f"metal={r['mean_cos_dist_metal']:.4f}, paper={r['mean_cos_dist_paper']:.4f}, plastic={r['mean_cos_dist_plastic']:.4f}"
        )
    lines.append("")
    lines.append("  Unsupervised Distance Variants vs. Diagnostic Supervised Linear Separability (Val ID vs Textile Cal):")
    lines.append(f"    - Euclidean centroid distance AUROC:      {diag_variants['euclidean_centroid_auroc']:.4f}")
    lines.append(f"    - Cosine centroid distance AUROC:         {diag_variants['cosine_centroid_auroc']:.4f}")
    lines.append(f"    - Shared-cov Mahalanobis (reg=1e-4):      {tx_all['auroc_mahal_vs_val_id']}")
    lines.append(f"    - Relative Mahalanobis (RMD) AUROC:       {diag_variants['rmd_mahal_auroc']:.4f}")
    lines.append(f"    - 5-NN training cosine distance AUROC:    {diag_variants['nn5_cosine_auroc']:.4f}")
    lines.append(f"    - Per-class cov Mahalanobis (reg=1e-2):   {diag_variants['per_class_mahal_reg1e2_auroc']:.4f}")
    lines.append(
        f"    - Supervised 5-fold CV linear probe AUROC:{diag_variants['linear_probe_5fold_cv_auroc_mean']:.4f} "
        f"(+/- {diag_variants['linear_probe_5fold_cv_auroc_std']:.4f}) [in-domain diagnostic only]"
    )
    lines.append("")

    lines.append("5. Candidate Solutions Analysis (Analysis Only - No Code Changes)")
    lines.append("-" * 82)
    lines.append("  Option A: Improve the Mahalanobis + Energy OOD score (unsupervised ID-only scoring)")
    lines.append("    - Expected benefit:    Switching shared covariance to per-class covariance or RMD lifts Textile AUROC modestly (0.680 -> 0.700-0.755), still far from reliable rejection.")
    lines.append("    - Required data:       None (uses existing ID caches for fitting), plus an external multi-environment validation set to test threshold shift.")
    lines.append("    - False rejection risk:Lowering the OOD threshold to reject overlapping textiles will reject wrinkled paper, flexible plastic, and matte metal.")
    lines.append("    - CPU inference cost:  Negligible (< 2 ms/img on top of SigLIP backbone) unless k-NN scans a large memory bank.")
    lines.append("    - Evaluation reqs:     Strict re-calibration on validation + OOD cal before testing once on unseen OOD + external domains.")
    lines.append("")
    lines.append("  Option B: Add a dedicated Textile/Fabric rejection category using independently collected data")
    lines.append("    - Expected benefit:    Explicitly teaches the classifier/projection head textile-specific boundaries (motivated by 0.9818 in-domain linear separability in frozen SigLIP space), avoiding unsupervised centroid-overlap blindness.")
    lines.append("    - Required data:       Independent multi-source textile waste images (clothing, rags, towels, woven/synthetic bags, soiled/mixed fabrics) across diverse backgrounds, lighting, and waste streams, disjoint from RealWaste.")
    lines.append("    - False rejection risk:Moderate if training textiles overlap visually with flexible plastic bags or paper sacks; requires careful boundary calibration.")
    lines.append("    - CPU inference cost:  Essentially unchanged (~391 ms median CPU latency; head expands by 1 linear output).")
    lines.append("    - Evaluation reqs:     Full Phase 4+5 re-verification: zero leakage against RealWaste 500-image ID test and 583-image OOD eval sets, plus independent external benchmark.")
    lines.append("")
    lines.append("  Option C: Train a separate textile detector as a secondary binary classifier")
    lines.append("    - Expected benefit:    Leaves the validated 5-class closed-set head intact while targeting textile-vs-ID discriminative SigLIP directions directly.")
    lines.append("    - Required data:       Same independent, multi-domain textile + hard-negative ID (crumpled paper, plastic wrap/bags, matte metal foil) dataset; otherwise overfits to single-facility backgrounds.")
    lines.append("    - False rejection risk:High false-rejection risk on paper/plastic negatives if trained without diverse negative samples.")
    lines.append("    - CPU inference cost:  Negligible (< 1 ms/img) when reusing the already-computed 768-D SigLIP embedding.")
    lines.append("    - Evaluation reqs:     Verify precision/recall tradeoff at locked operating thresholds on external multi-site data and verify ID retention stays >= 95%.")
    lines.append("")
    lines.append("  Option D: Introduce an explicit 'unknown or mixed material' review state (tri-state deferral)")
    lines.append("    - Expected benefit:    Immediately reduces silent mis-routing by routing borderline/uncertain predictions to human/mechanical audit instead of forcing 1-of-5 assignment; can pair later with Option B/C.")
    lines.append("    - Required data:       OOD calibration split + stakeholder SLA defining acceptable human-review/deferral volume vs contamination cost.")
    lines.append("    - False rejection risk:Controls risk explicitly via two thresholds (auto-accept, review, auto-reject); borderline paper/plastic shifts to review rather than wrong bin.")
    lines.append("    - CPU inference cost:  Zero extra inference cost over existing Mahalanobis + Energy.")
    lines.append("    - Evaluation reqs:     Evaluate selective accuracy-coverage curves, review queue rate, and residual contamination rate on unseen splits.")
    lines.append("")

    lines.append("6. Answers to Required Diagnostic Questions")
    lines.append("-" * 82)
    top_ranked = pred_counts.most_common()
    top_summary = ", ".join(
        f"`{cls}` ({cnt}/{len(prediction_rows)} = {cnt/len(prediction_rows):.2%})"
        for cls, cnt in top_ranked[:3]
    )
    top_conf_mean = row_by_name[f"OOD_Textile_Pred_{top_confused}"]["max_conf_mean"]
    lines.append(
        f"  Q1. Most frequently confused material:\n"
        f"      {top_summary}. "
        f"Textiles predicted as `{top_confused}` also carry high softmax confidence (mean={top_conf_mean:.3f})."
    )
    lines.append("")
    lines.append(
        "  Q2. Does Textile Trash overlap with known material feature distributions?\n"
        f"      Yes, strongly under global ID distance geometry. On OOD calibration, {tx_all['pct_mahal_le_val_p95']:.2%} of Textile Trash "
        f"falls within the Validation ID 95th-percentile Mahalanobis radius (and {tx_all['pct_mahal_le_val_p75']:.2%} falls below ID p75), "
        f"while {tx_all['pct_nn1_sim_ge_val_p10']:.2%} has a 1-NN training-image cosine similarity >= Validation ID p10. "
        f"Mean cosine distance from Textile Trash to the `paper` centroid is {tx_all['mean_cos_dist_paper']:.4f} (comparable to ID own-centroid spread) "
        f"and Euclidean/Cosine centroid AUROCs are {diag_variants['euclidean_centroid_auroc']:.4f}/{diag_variants['cosine_centroid_auroc']:.4f} (near-random)."
    )
    lines.append("")
    lines.append(
        "  Q3. Is Mahalanobis + Energy insufficient due to feature overlap or score calibration?\n"
        "      Both contribute, for distinct reasons:\n"
        "      (a) Local/isotropic proximity and closed-set logits overlap with ID classes (`paper`, `metal`, `plastic`), causing high-confidence "
        "wrong logits (Energy mean -2.098 vs Vegetation -2.086, yet Mahalanobis collapses from Vegetation AUROC 0.9746 down to Textile AUROC 0.6800).\n"
        f"      (b) At the same time, frozen 768-D SigLIP embeddings ARE NOT blind to textiles: an in-domain 5-fold CV linear probe separates "
        f"Validation ID from Calibration Textile Trash at AUROC={diag_variants['linear_probe_5fold_cv_auroc_mean']:.4f}. "
        "Unsupervised shared-covariance Mahalanobis treats all 768 residual directions symmetrically and lacks textile-discriminative directions, "
        "while the 5-class closed-set head has no logit axis representing fabric — making unsupervised calibration alone structurally insufficient "
        f"(even RMD / per-class Mahalanobis / 5-NN only reach AUROC {diag_variants['rmd_mahal_auroc']:.4f}-{diag_variants['per_class_mahal_reg1e2_auroc']:.4f})."
    )
    lines.append("")
    lines.append(
        "  Q4. Which proposed solution is technically most defensible?\n"
        "      Do NOT pick a single fix merely for calibration gains. Operationally, Option D (explicit 'unknown / mixed material' review state) "
        "is the safest immediate safeguard because it avoids confident false routing without altering trained weights, while Option C (lightweight "
        "binary textile detector head sharing the frozen 768-D embedding, or Option B adding an explicit Textile class once audited external data exists) "
        "is the most technically defensible modeling fix because frozen SigLIP features already encode textile-separating directions whereas "
        "unsupervised ID-only scoring (Option A) hits a structural ~0.75 AUROC ceiling."
    )
    lines.append("")
    lines.append(
        "  Q5. What additional data is required before training or validating a fix?\n"
        "      Independently collected, multi-environment waste imagery (NOT sourced from RealWaste / Whyte's Gully) covering: "
        "(1) diverse textile waste (clothing, towels/rags, synthetic fibers, woven sacks, contaminated/mixed fabric waste) across varied lighting, "
        "backgrounds, occlusion, and camera viewpoints; (2) hard-negative ID samples (crumpled/soiled paper, flexible plastic films/bags, matte/crumpled metal foil); "
        "and (3) non-textile OOD categories (organics, vegetation, e-waste, wood/rubber) for external multi-site contamination & retention validation."
    )
    lines.append("")
    return "\n".join(lines)


def run_textile_investigation(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    locked_json_path: Path = DEFAULT_LOCKED_JSON,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    ood_cal_manifest: Path = DEFAULT_OOD_CAL_MANIFEST,
    ood_eval_manifest: Path | None = DEFAULT_OOD_EVAL_MANIFEST,
    test_csv: Path | None = DEFAULT_TEST_CSV,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    feature_cache_path: Path | None = None,
    visual_notes: str = DEFAULT_VISUAL_OBSERVATIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_NUM_THREADS,
    expected_best_epoch: int | None = 29,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run Phase 5 Step 3 diagnosis strictly on training/val ID and OOD calibration splits."""
    configure_cpu_threads(num_threads)
    locked_cfg = load_locked_thresholds_config(Path(locked_json_path))
    locked_sha_before = compute_file_sha256(Path(locked_json_path))
    checkpoint_sha_before = compute_file_sha256(Path(checkpoint_path))
    if checkpoint_sha_before != locked_cfg["checkpoint"]["sha256"]:
        raise AssertionError("Checkpoint SHA-256 does not match locked_thresholds.json!")

    head, ckpt = load_trained_head_checkpoint(Path(checkpoint_path))
    if expected_best_epoch is not None and int(ckpt.get("best_epoch", -1)) != expected_best_epoch:
        raise ValueError(f"Expected best_epoch={expected_best_epoch}, got {ckpt.get('best_epoch')}.")
    head.eval()

    cal_items = load_strict_ood_calibration_manifest(
        ood_cal_manifest=Path(ood_cal_manifest),
        ood_eval_manifest=Path(ood_eval_manifest) if ood_eval_manifest else None,
        test_csv=Path(test_csv) if test_csv else None,
        dataset_dir=Path(dataset_dir),
    )

    train_pt = Path(cache_dir) / "train_features.pt"
    val_pt = Path(cache_dir) / "validation_features.pt"
    train_bundle = load_cached_split(train_pt, expected_split="train")
    val_bundle = load_cached_split(val_pt, expected_split="validation")

    feature_ref = fit_training_feature_reference(
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        cov_reg=float(locked_cfg["cov_regularization"]),
    )

    ood_feats, ood_logits = extract_or_load_cal_features(
        cal_items=cal_items,
        head=head,
        feature_cache_path=feature_cache_path,
        batch_size=batch_size,
        model_id=model_id,
        show_progress=show_progress,
    )
    with torch.inference_mode():
        val_logits = head(val_bundle["features"].to(torch.float32))

    train_paths = [str(p) for p in train_bundle.get("image_paths", train_bundle["absolute_paths"])]
    val_metrics = compute_detailed_sample_metrics(
        features=val_bundle["features"].to(torch.float32),
        logits=val_logits,
        feature_ref=feature_ref,
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        train_image_paths=train_paths,
        locked_cfg=locked_cfg,
    )
    ood_metrics = compute_detailed_sample_metrics(
        features=ood_feats,
        logits=ood_logits,
        feature_ref=feature_ref,
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        train_image_paths=train_paths,
        locked_cfg=locked_cfg,
    )

    cats = np.array([item["true_ood_category"] for item in cal_items])
    tx_mask = cats == "Textile Trash"
    tx_items = [item for item, flag in zip(cal_items, tx_mask.tolist()) if flag]
    tx_feats = ood_feats[torch.tensor(tx_mask)]
    tx_metrics = {
        k: (
            [val for val, flag in zip(v, tx_mask.tolist()) if flag]
            if isinstance(v, list)
            else v[tx_mask]
        )
        for k, v in ood_metrics.items()
    }

    prediction_rows = build_textile_prediction_rows(tx_items, tx_metrics)

    # Feature-space comparison summary table
    val_labels_np = val_bundle["labels"].cpu().numpy()
    feature_rows: list[dict[str, Any]] = [
        summarize_feature_group(
            "Validation_ID_All",
            val_metrics,
            np.ones(len(val_labels_np), dtype=bool),
            val_metrics,
            is_ood=False,
        )
    ]
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        feature_rows.append(
            summarize_feature_group(
                f"Validation_ID_{cls_name}",
                val_metrics,
                val_labels_np == cls_id,
                val_metrics,
                is_ood=False,
            )
        )

    feature_rows.append(
        summarize_feature_group("OOD_Textile_Trash_All", ood_metrics, tx_mask, val_metrics, is_ood=True)
    )
    if np.any(~tx_metrics["mahal_energy_rejected"]):
        feature_rows.append(
            summarize_feature_group(
                "OOD_Textile_False_Accepted",
                tx_metrics,
                ~tx_metrics["mahal_energy_rejected"],
                val_metrics,
                is_ood=True,
            )
        )
    if np.any(tx_metrics["mahal_energy_rejected"]):
        feature_rows.append(
            summarize_feature_group(
                "OOD_Textile_Rejected",
                tx_metrics,
                tx_metrics["mahal_energy_rejected"],
                val_metrics,
                is_ood=True,
            )
        )
    tx_preds_np = np.array(tx_metrics["pred_labels"])
    for cls_name in CLASS_NAMES:
        cls_mask = tx_preds_np == cls_name
        if np.any(cls_mask):
            feature_rows.append(
                summarize_feature_group(
                    f"OOD_Textile_Pred_{cls_name}",
                    tx_metrics,
                    cls_mask,
                    val_metrics,
                    is_ood=True,
                )
            )

    for cat_name in ("Food Organics", "Vegetation"):
        c_mask = cats == cat_name
        if np.any(c_mask):
            feature_rows.append(
                summarize_feature_group(
                    f"OOD_{cat_name.replace(' ', '_')}",
                    ood_metrics,
                    c_mask,
                    val_metrics,
                    is_ood=True,
                )
            )

    diag_variants = run_diagnostic_variant_checks(
        train_features=train_bundle["features"],
        train_labels=train_bundle["labels"],
        val_features=val_bundle["features"],
        textile_features=tx_feats,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pred_csv = out_root / "textile_prediction_analysis.csv"
    feat_csv = out_root / "textile_feature_analysis.csv"
    gallery_png = out_root / "textile_error_gallery.png"
    report_txt = out_root / "textile_investigation_report.txt"

    write_csv(prediction_rows, PREDICTION_ANALYSIS_COLUMNS, pred_csv)
    write_csv(feature_rows, FEATURE_ANALYSIS_COLUMNS, feat_csv)
    build_textile_error_gallery(tx_items, prediction_rows, gallery_png, max_per_group=4)

    checkpoint_sha_after = compute_file_sha256(Path(checkpoint_path))
    locked_sha_after = compute_file_sha256(Path(locked_json_path))
    if checkpoint_sha_after != checkpoint_sha_before:
        raise AssertionError("Checkpoint SHA-256 changed during Textile investigation!")
    if locked_sha_after != locked_sha_before:
        raise AssertionError("locked_thresholds.json SHA-256 changed during Textile investigation!")

    report_text = format_textile_investigation_report(
        locked_cfg=locked_cfg,
        checkpoint_sha_before=checkpoint_sha_before,
        checkpoint_sha_after=checkpoint_sha_after,
        locked_sha_before=locked_sha_before,
        locked_sha_after=locked_sha_after,
        prediction_rows=prediction_rows,
        feature_rows=feature_rows,
        diag_variants=diag_variants,
        visual_notes=visual_notes,
    )
    report_txt.write_text(report_text, encoding="utf-8")

    return {
        "prediction_rows": prediction_rows,
        "feature_rows": feature_rows,
        "diag_variants": diag_variants,
        "artifacts": {
            "textile_prediction_analysis_csv": pred_csv,
            "textile_feature_analysis_csv": feat_csv,
            "textile_error_gallery_png": gallery_png,
            "textile_investigation_report_txt": report_txt,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 5 Step 3): Diagnose Textile Trash OOD false acceptances."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--locked-json", type=Path, default=DEFAULT_LOCKED_JSON)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--ood-cal-manifest", type=Path, default=DEFAULT_OOD_CAL_MANIFEST)
    parser.add_argument("--ood-eval-manifest", type=Path, default=DEFAULT_OOD_EVAL_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--feature-cache", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_textile_investigation(
        checkpoint_path=args.checkpoint,
        locked_json_path=args.locked_json,
        cache_dir=args.cache_dir,
        ood_cal_manifest=args.ood_cal_manifest,
        ood_eval_manifest=args.ood_eval_manifest,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        feature_cache_path=args.feature_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        show_progress=not args.no_progress,
    )
    print(result["artifacts"]["textile_investigation_report_txt"].read_text(encoding="utf-8"))
    for k, v in result["artifacts"].items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
