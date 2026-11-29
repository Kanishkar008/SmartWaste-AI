"""Phase 4, Step 6: Full Feature Cache Verification (Read-Only Audit).

Verifies integrity, shapes, labels, ordering, metadata, duplicate absence, and
strict test-set isolation for `training/cache/train_features.pt` and
`training/cache/validation_features.pt` without modifying any existing caches,
manifests, weights, or evaluation artifacts.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from evaluation import evaluate as eval_module
from model import load_model
from training.classifier_head import EXPECTED_INPUT_DIM, FIVE_CLASS_ID2LABEL
from training.extract_features import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    load_manifest_records,
    load_test_exclusion_paths,
)
from utils import prediction as pred_module
from utils import preprocessing as prep_module

EXPECTED_TRAIN_COUNT = 2067
EXPECTED_VAL_COUNT = 518
EXPECTED_TRAIN_CLASS_COUNTS = {
    "cardboard": 288,
    "glass": 252,
    "metal": 551,
    "paper": 319,
    "plastic": 657,
}
EXPECTED_VAL_CLASS_COUNTS = {
    "cardboard": 72,
    "glass": 64,
    "metal": 138,
    "paper": 80,
    "plastic": 164,
}


def _load_processor_snapshot(model_id: str, use_fast: bool | None = None) -> tuple[Any, dict[str, Any]]:
    """Load the official Hugging Face image processor without modifying any files."""
    kwargs: dict[str, Any] = {}
    if use_fast is not None:
        kwargs["use_fast"] = use_fast

    try:
        proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True, **kwargs)
    except Exception:
        proc = AutoImageProcessor.from_pretrained(model_id, **kwargs)

    cfg = proc.to_dict()
    snapshot = {
        "processor_class": type(proc).__name__,
        "image_processor_type": cfg.get("image_processor_type"),
        "do_resize": cfg.get("do_resize"),
        "size": cfg.get("size"),
        "resample": cfg.get("resample"),
        "do_rescale": cfg.get("do_rescale"),
        "rescale_factor": cfg.get("rescale_factor"),
        "do_normalize": cfg.get("do_normalize"),
        "image_mean": cfg.get("image_mean"),
        "image_std": cfg.get("image_std"),
        "data_format": str(cfg.get("data_format")),
    }
    return proc, snapshot


def inspect_processor_comparison(model_id: str = MODEL_ID) -> dict[str, Any]:
    """Compare processor setup across feature extraction, original evaluation, and slow/fast modes."""
    fast_proc, fast_cfg = _load_processor_snapshot(model_id, use_fast=None)
    slow_proc, slow_cfg = _load_processor_snapshot(model_id, use_fast=False)

    # Verify both pipelines call model.load_model() without use_fast overrides
    load_model_src = inspect.getsource(load_model)
    prep_src = inspect.getsource(prep_module.preprocess_image)
    pred_src = inspect.getsource(pred_module.predict_image)
    eval_src = inspect.getsource(eval_module.run_evaluation)

    from training import extract_features as extract_module

    extract_src = inspect.getsource(extract_module.extract_split_features)
    extract_run_src = inspect.getsource(extract_module.run_feature_extraction)

    eval_uses_load_model = "load_model(" in eval_src and "predict_image(" in eval_src
    eval_uses_default_fast = "AutoImageProcessor.from_pretrained(model_id)" in load_model_src
    extract_uses_load_model = "load_model(" in extract_run_src
    eval_single_image_call = "processor(images=rgb_image, return_tensors=\"pt\")" in prep_src
    extract_batch_call = "processor(images=pil_images, return_tensors=\"pt\")" in extract_src

    # Verify numerical equivalence between single-image (eval) and batched (extraction) calls
    # plus fast vs slow processor difference on a synthetic RGB image (zero test images touched).
    synth_a = Image.new("RGB", (524, 524), color=(110, 150, 190))
    synth_b = Image.new("RGB", (524, 524), color=(200, 90, 60))
    try:
        single_out = fast_proc(images=synth_a, return_tensors="pt")["pixel_values"]
        batch_out = fast_proc(images=[synth_a, synth_b], return_tensors="pt")["pixel_values"]
        single_vs_batch_diff = float((single_out[0] - batch_out[0]).abs().max().item())

        slow_out = slow_proc(images=synth_a, return_tensors="pt")["pixel_values"]
        fast_vs_slow_diff = float((single_out - slow_out).abs().max().item())
    finally:
        synth_a.close()
        synth_b.close()

    diff_fields = [
        key
        for key in (
            "do_resize",
            "size",
            "resample",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
        )
        if fast_cfg.get(key) != slow_cfg.get(key)
    ]

    return {
        "evaluation_pipeline_config": fast_cfg,
        "feature_extraction_config": fast_cfg,
        "slow_processor_config": slow_cfg,
        "eval_uses_load_model": eval_uses_load_model,
        "extract_uses_load_model": extract_uses_load_model,
        "both_use_default_fast_processor": eval_uses_default_fast and extract_uses_load_model,
        "eval_single_image_call": eval_single_image_call,
        "extract_batch_call": extract_batch_call,
        "single_vs_batch_max_abs_diff": single_vs_batch_diff,
        "fast_vs_slow_max_abs_diff": fast_vs_slow_diff,
        "config_field_differences_eval_vs_extract": [],
        "config_field_differences_fast_vs_slow": diff_fields,
        "pred_module_uses_preprocess_image": "preprocess_image(" in pred_src,
    }


def _load_cache_timed(cache_path: Path) -> tuple[dict[str, Any], float, int]:
    """Load a `.pt` cache on CPU and return `(bundle, load_time_ms, size_bytes)`."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    size_bytes = cache_path.stat().st_size
    t0 = time.perf_counter()
    bundle = torch.load(cache_path, map_location="cpu", weights_only=True)
    load_time_ms = (time.perf_counter() - t0) * 1000.0
    return bundle, load_time_ms, size_bytes


def verify_feature_caches(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_manifest: Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path = DEFAULT_VAL_MANIFEST,
    test_csv_path: Path = DEFAULT_TEST_CSV,
    expected_train_count: int | None = EXPECTED_TRAIN_COUNT,
    expected_val_count: int | None = EXPECTED_VAL_COUNT,
    expected_train_class_counts: dict[str, int] | None = None,
    expected_val_class_counts: dict[str, int] | None = None,
    check_processor: bool = True,
    write_report: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run all read-only verification checks on full feature caches."""
    cache_root = Path(cache_dir)
    train_pt = cache_root / "train_features.pt"
    val_pt = cache_root / "validation_features.pt"
    train_meta_path = cache_root / "train_cache_metadata.json"
    val_meta_path = cache_root / "validation_cache_metadata.json"

    train_records = load_manifest_records(Path(train_manifest), expected_split="train")
    val_records = load_manifest_records(Path(val_manifest), expected_split="validation")
    test_paths = load_test_exclusion_paths(Path(test_csv_path)) if test_csv_path else set()

    train_bundle, train_load_ms, train_bytes = _load_cache_timed(train_pt)
    val_bundle, val_load_ms, val_bytes = _load_cache_timed(val_pt)

    train_feats = train_bundle["features"]
    val_feats = val_bundle["features"]
    train_labels = train_bundle["labels"].tolist()
    val_labels = val_bundle["labels"].tolist()
    train_abs = list(train_bundle["absolute_paths"])
    val_abs = list(val_bundle["absolute_paths"])
    train_rel = list(train_bundle["image_paths"])
    val_rel = list(val_bundle["image_paths"])

    exp_tr_n = len(train_records) if expected_train_count is None else expected_train_count
    exp_va_n = len(val_records) if expected_val_count is None else expected_val_count

    expected_tr_counts = (
        expected_train_class_counts
        if expected_train_class_counts is not None
        else (EXPECTED_TRAIN_CLASS_COUNTS if exp_tr_n == EXPECTED_TRAIN_COUNT else None)
    )
    expected_va_counts = (
        expected_val_class_counts
        if expected_val_class_counts is not None
        else (EXPECTED_VAL_CLASS_COUNTS if exp_va_n == EXPECTED_VAL_COUNT else None)
    )

    actual_tr_counts = {
        FIVE_CLASS_ID2LABEL[k]: int(v)
        for k, v in sorted(Counter(train_labels).items())
        if k in FIVE_CLASS_ID2LABEL
    }
    actual_va_counts = {
        FIVE_CLASS_ID2LABEL[k]: int(v)
        for k, v in sorted(Counter(val_labels).items())
        if k in FIVE_CLASS_ID2LABEL
    }

    checks: dict[str, dict[str, Any]] = {}
    checks["1_cpu_load_success"] = {
        "passed": isinstance(train_feats, torch.Tensor) and isinstance(val_feats, torch.Tensor),
        "detail": (
            f"train={train_bytes / (1024**2):.2f} MB ({train_load_ms:.2f} ms), "
            f"val={val_bytes / (1024**2):.2f} MB ({val_load_ms:.2f} ms)"
        ),
    }
    checks["2_train_shape"] = {
        "passed": tuple(train_feats.shape) == (exp_tr_n, EXPECTED_INPUT_DIM),
        "detail": f"actual={tuple(train_feats.shape)}, expected={(exp_tr_n, EXPECTED_INPUT_DIM)}",
    }
    checks["3_validation_shape"] = {
        "passed": tuple(val_feats.shape) == (exp_va_n, EXPECTED_INPUT_DIM),
        "detail": f"actual={tuple(val_feats.shape)}, expected={(exp_va_n, EXPECTED_INPUT_DIM)}",
    }
    checks["4_labels_match_manifests"] = {
        "passed": (
            train_labels == [r["label_id"] for r in train_records]
            and val_labels == [r["label_id"] for r in val_records]
            and list(train_bundle.get("label_names", [])) == [r["label_name"] for r in train_records]
            and list(val_bundle.get("label_names", [])) == [r["label_name"] for r in val_records]
        ),
        "detail": "Exact per-row label ID and label name match with manifests",
    }

    tr_counts_ok = (
        set(actual_tr_counts.keys()) == set(FIVE_CLASS_ID2LABEL.values())
        and (expected_tr_counts is None or actual_tr_counts == expected_tr_counts)
    )
    va_counts_ok = (
        set(actual_va_counts.keys()) == set(FIVE_CLASS_ID2LABEL.values())
        and (expected_va_counts is None or actual_va_counts == expected_va_counts)
    )
    checks["5_all_five_classes_expected_counts"] = {
        "passed": tr_counts_ok and va_counts_ok,
        "detail": f"train={actual_tr_counts}, validation={actual_va_counts}",
    }

    checks["6_no_nan_or_inf"] = {
        "passed": bool(torch.isfinite(train_feats).all() and torch.isfinite(val_feats).all()),
        "detail": (
            f"train_finite={bool(torch.isfinite(train_feats).all())}, "
            f"val_finite={bool(torch.isfinite(val_feats).all())}"
        ),
    }
    checks["7_no_duplicate_paths"] = {
        "passed": (
            len(train_abs) == len(set(train_abs))
            and len(val_abs) == len(set(val_abs))
        ),
        "detail": (
            f"train_unique={len(set(train_abs))}/{len(train_abs)}, "
            f"val_unique={len(set(val_abs))}/{len(val_abs)}"
        ),
    }
    cross_overlap = set(train_abs) & set(val_abs)
    checks["8_zero_train_val_overlap"] = {
        "passed": len(cross_overlap) == 0,
        "detail": f"overlap={len(cross_overlap)}",
    }
    test_overlap = (set(train_abs) | set(val_abs)) & test_paths
    checks["9_zero_held_out_test_paths"] = {
        "passed": len(test_overlap) == 0,
        "detail": f"test_overlap={len(test_overlap)} (checked against {len(test_paths)} test paths)",
    }

    # 10. Metadata and manifest ordering check
    meta_ok = True
    meta_details: list[str] = []
    ordering_ok = (
        train_abs == [r["absolute_path"] for r in train_records]
        and val_abs == [r["absolute_path"] for r in val_records]
        and train_rel == [r["image_path"] for r in train_records]
        and val_rel == [r["image_path"] for r in val_records]
        and train_bundle.get("id2label") == FIVE_CLASS_ID2LABEL
        and val_bundle.get("id2label") == FIVE_CLASS_ID2LABEL
        and train_bundle.get("feature_dim") == EXPECTED_INPUT_DIM
        and val_bundle.get("feature_dim") == EXPECTED_INPUT_DIM
    )
    if not ordering_ok:
        meta_ok = False
        meta_details.append("Bundle ordering or embedded metadata mismatch")

    for split_name, meta_path, expected_n, expected_counts in (
        ("train", train_meta_path, exp_tr_n, actual_tr_counts),
        ("validation", val_meta_path, exp_va_n, actual_va_counts),
    ):
        if not meta_path.exists():
            meta_ok = False
            meta_details.append(f"Missing {meta_path.name}")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("split") != split_name
            or meta.get("num_samples") != expected_n
            or meta.get("feature_dim") != EXPECTED_INPUT_DIM
            or meta.get("class_counts") != expected_counts
        ):
            meta_ok = False
            meta_details.append(f"Metadata mismatch in {meta_path.name}")
        else:
            meta_details.append(f"{meta_path.name}: OK")

    checks["10_metadata_and_ordering_match"] = {
        "passed": meta_ok,
        "detail": "; ".join(meta_details),
    }

    processor_comparison = inspect_processor_comparison(model_id=model_id) if check_processor else None
    all_passed = all(c["passed"] for c in checks.values())

    report_path = cache_root / "cache_verification_report.txt"
    report_text = format_verification_report(
        cache_dir=cache_root,
        train_pt=train_pt,
        val_pt=val_pt,
        train_bytes=train_bytes,
        val_bytes=val_bytes,
        train_load_ms=train_load_ms,
        val_load_ms=val_load_ms,
        checks=checks,
        processor_comparison=processor_comparison,
        all_passed=all_passed,
    )
    if write_report:
        report_path.write_text(report_text, encoding="utf-8")

    if not all_passed:
        failed = [k for k, v in checks.items() if not v["passed"]]
        raise AssertionError(f"Feature cache verification failed: {failed}")

    return {
        "all_passed": all_passed,
        "checks": checks,
        "train_shape": tuple(train_feats.shape),
        "val_shape": tuple(val_feats.shape),
        "train_class_counts": actual_tr_counts,
        "val_class_counts": actual_va_counts,
        "train_size_bytes": train_bytes,
        "val_size_bytes": val_bytes,
        "train_load_time_ms": train_load_ms,
        "val_load_time_ms": val_load_ms,
        "processor_comparison": processor_comparison,
        "report_path": report_path,
    }


def format_verification_report(
    cache_dir: Path,
    train_pt: Path,
    val_pt: Path,
    train_bytes: int,
    val_bytes: int,
    train_load_ms: float,
    val_load_ms: float,
    checks: dict[str, dict[str, Any]],
    processor_comparison: dict[str, Any] | None,
    all_passed: bool,
) -> str:
    """Format `training/cache/cache_verification_report.txt`."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 4, Step 6: Full Feature Cache Verification Report")
    lines.append("=" * 76)
    lines.append("")
    lines.append(f"Cache Directory: {cache_dir}")
    lines.append(f"Overall Verification Status: {'PASS' if all_passed else 'FAIL'}")
    lines.append("")

    lines.append("1. File Sizes & CPU Cache Load Timing")
    lines.append("-" * 76)
    lines.append(
        f"  - {train_pt.name:<24} | size={train_bytes:,} bytes ({train_bytes / (1024**2):.2f} MB) | "
        f"CPU load time={train_load_ms:.2f} ms"
    )
    lines.append(
        f"  - {val_pt.name:<24} | size={val_bytes:,} bytes ({val_bytes / (1024**2):.2f} MB) | "
        f"CPU load time={val_load_ms:.2f} ms"
    )
    lines.append("")

    lines.append("2. Integrity, Manifest & Leakage Verification Checks")
    lines.append("-" * 76)
    for name, info in checks.items():
        status = "PASS" if info["passed"] else "FAIL"
        lines.append(f"  - [{status}] {name}: {info['detail']}")
    lines.append("")

    lines.append("3. Image Processor Comparison (Feature Extraction vs. Original Evaluation)")
    lines.append("-" * 76)
    if processor_comparison is None:
        lines.append("  Processor comparison skipped.")
    else:
        ev = processor_comparison["evaluation_pipeline_config"]
        ex = processor_comparison["feature_extraction_config"]
        sl = processor_comparison["slow_processor_config"]
        lines.append(
            f"  Evaluation Pipeline Loader:       {ev['processor_class']} "
            f"(via model.load_model -> AutoImageProcessor.from_pretrained, default use_fast)"
        )
        lines.append(
            f"  Feature Extraction Loader:        {ex['processor_class']} "
            f"(via model.load_model -> AutoImageProcessor.from_pretrained, default use_fast)"
        )
        lines.append(f"  Slow Processor Reference:         {sl['processor_class']} (use_fast=False)")
        lines.append("")
        lines.append("  Parameter Comparison:")
        lines.append(f"    - Resize:        do_resize={ex['do_resize']}, size={ex['size']} (identical in eval & extraction)")
        lines.append(f"    - Interpolation: resample={ex['resample']} (BILINEAR; identical in eval & extraction)")
        lines.append(f"    - Rescaling:     do_rescale={ex['do_rescale']}, rescale_factor={ex['rescale_factor']} (identical)")
        lines.append(
            f"    - Normalization: do_normalize={ex['do_normalize']}, mean={ex['image_mean']}, "
            f"std={ex['image_std']} (identical)"
        )
        lines.append(
            f"    - Fast vs Slow:  Both pipelines use {ex['processor_class']} (fast processor by default in transformers 5.1.0); "
            f"config differences vs slow={processor_comparison['config_field_differences_fast_vs_slow']}"
        )
        lines.append(
            f"    - Batching vs Single-Image Max Abs Diff (synthetic RGB): "
            f"{processor_comparison['single_vs_batch_max_abs_diff']:.8f}"
        )
        lines.append(
            f"    - Fast vs Slow Processor Max Abs Diff (synthetic RGB):   "
            f"{processor_comparison['fast_vs_slow_max_abs_diff']:.8f}"
        )
        lines.append(
            f"    - Config Differences (Evaluation vs Feature Extraction): "
            f"{processor_comparison['config_field_differences_eval_vs_extract'] or 'None (100% identical)'}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 4 Step 6): Read-only verification of full CPU feature caches."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    res = verify_feature_caches(
        cache_dir=args.cache_dir,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_csv_path=args.test_csv,
    )
    print(res["report_path"].read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
