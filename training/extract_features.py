"""Memory-safe CPU feature extraction using frozen SigLIP vision backbone.

Extracts 768-D image embeddings from `model.vision_model(pixel_values)` via
`torch.mean(outputs.last_hidden_state, dim=1)` inside `torch.inference_mode()`.
Never uses `pooler_output`, never uses the 6-class head, never loads all images
into RAM, and never accesses the held-out test set.
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import gc
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_ID
from model import load_model
from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FIVE_CLASS_LABEL2ID,
)

DEFAULT_TRAIN_MANIFEST = PROJECT_ROOT / "evaluation" / "results" / "train_manifest.csv"
DEFAULT_VAL_MANIFEST = PROJECT_ROOT / "evaluation" / "results" / "validation_manifest.csv"
DEFAULT_TEST_CSV = PROJECT_ROOT / "evaluation" / "results" / "five_class_predictions.csv"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "training" / "cache"
DEFAULT_PILOT_CACHE_DIR = PROJECT_ROOT / "training" / "pilot_cache"

DEFAULT_BATCH_SIZE = 2
MAX_BATCH_SIZE = 4
DEFAULT_CPU_THREADS = 4
DEFAULT_MIN_AVAILABLE_RAM_GB = 1.5
DEFAULT_PILOT_TRAIN_PER_CLASS = 10
DEFAULT_PILOT_VAL_PER_CLASS = 4
DEFAULT_PILOT_SEED = 42


class InsufficientMemoryError(RuntimeError):
    """Raised when available RAM is below the safety threshold before model loading."""


def normalize_abs_path(path_str: str | Path) -> str:
    """Normalize a path to canonical case-folded absolute string."""
    p = Path(path_str)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return os.path.normcase(str(p.resolve()))


def get_available_ram_gb() -> float | None:
    """Return currently available physical system RAM in GiB (Windows & Linux)."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return float(mem.ullAvailPhys) / (1024.0**3)
        return None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0**2)
    return None


def get_process_memory_mb() -> tuple[float | None, float | None]:
    """Return `(current_rss_mb, peak_rss_mb)` for the current Python process."""
    if os.name == "nt":
        import ctypes.wintypes as wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                cur_mb = float(counters.WorkingSetSize) / (1024.0**2)
                peak_mb = float(counters.PeakWorkingSetSize) / (1024.0**2)
                return cur_mb, peak_mb
        except Exception:
            return None, None
        return None, None

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_mb = float(usage.ru_maxrss) / 1024.0
        return None, peak_mb
    except Exception:
        return None, None


def check_system_memory(min_ram_gb: float = DEFAULT_MIN_AVAILABLE_RAM_GB) -> float | None:
    """Inspect free RAM and emit a clear warning if below `min_ram_gb`."""
    avail_gb = get_available_ram_gb()
    if avail_gb is not None and avail_gb < min_ram_gb:
        warnings.warn(
            f"Low available system RAM detected ({avail_gb:.2f} GB < {min_ram_gb:.2f} GB recommended). "
            "Keep batch_size<=2 and num_threads<=4, and close background applications if needed.",
            ResourceWarning,
            stacklevel=2,
        )
    return avail_gb


def configure_cpu_threads(num_threads: int = DEFAULT_CPU_THREADS) -> int:
    """Set PyTorch intra-op CPU threads conservatively."""
    if num_threads <= 0:
        raise ValueError(f"num_threads must be positive, got {num_threads}.")
    torch.set_num_threads(num_threads)
    return torch.get_num_threads()


def load_manifest_records(manifest_path: Path, expected_split: str | None = None) -> list[dict[str, Any]]:
    """Read a train/validation manifest CSV in deterministic order and validate labels."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label_name = str(row["label"]).strip().lower()
            if label_name not in FIVE_CLASS_LABEL2ID:
                raise ValueError(
                    f"Invalid label '{label_name}' in {manifest_path}; "
                    f"expected one of {sorted(FIVE_CLASS_LABEL2ID.keys())}."
                )
            if expected_split and str(row.get("split", "")).strip().lower() != expected_split:
                raise ValueError(
                    f"Manifest {manifest_path} contains row with split='{row.get('split')}', "
                    f"expected '{expected_split}'."
                )

            raw_path = str(row["image_path"])
            abs_candidate = row.get("absolute_path") or raw_path
            norm_abs = normalize_abs_path(abs_candidate)
            records.append(
                {
                    "image_path": raw_path,
                    "absolute_path": norm_abs,
                    "label_name": label_name,
                    "label_id": FIVE_CLASS_LABEL2ID[label_name],
                }
            )

    if not records:
        raise ValueError(f"Manifest {manifest_path} is empty.")
    return records


def load_test_exclusion_paths(test_csv_path: Path) -> set[str]:
    """Read ONLY normalized path strings from the held-out test CSV (never loads test images)."""
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Held-out test CSV not found: {test_csv_path}")

    excluded: set[str] = set()
    dataset_root = PROJECT_ROOT / "data" / "realwaste"
    with test_csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = Path(str(row["image_path"]))
            if raw.is_absolute():
                excluded.add(os.path.normcase(str(raw.resolve())))
            elif (dataset_root / raw).exists():
                excluded.add(os.path.normcase(str((dataset_root / raw).resolve())))
            else:
                excluded.add(normalize_abs_path(raw))
    return excluded


def validate_manifests_disjoint(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_paths: set[str] | None = None,
) -> None:
    """Verify train and validation manifests are disjoint and contain zero held-out test paths."""
    train_abs = {r["absolute_path"] for r in train_records}
    val_abs = {r["absolute_path"] for r in val_records}

    both_splits = train_abs & val_abs
    if both_splits:
        raise ValueError(
            f"Data leakage detected: {len(both_splits)} paths appear in both train and validation manifests."
        )

    if test_paths:
        train_leak = train_abs & test_paths
        val_leak = val_abs & test_paths
        if train_leak or val_leak:
            raise ValueError(
                f"Held-out test leakage detected! train_overlap={len(train_leak)}, val_overlap={len(val_leak)}."
            )


def prepare_frozen_vision_backbone(model: Any) -> Any:
    """Extract `model.vision_model`, freeze every parameter, and set eval mode."""
    vision_model = getattr(model, "vision_model", None)
    if vision_model is None:
        raise ValueError("Model does not expose `vision_model` attribute.")

    for param in model.parameters():
        param.requires_grad = False
    for param in vision_model.parameters():
        param.requires_grad = False

    model.eval()
    vision_model.eval()
    return vision_model


def extract_mean_pooled_batch(
    vision_model: Any,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Run frozen `vision_model` under `torch.inference_mode()` and mean-pool `last_hidden_state`.

    Explicitly avoids `pooler_output` and the 6-class `classifier`.
    """
    with torch.inference_mode():
        outputs = vision_model(pixel_values=pixel_values)
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if last_hidden_state is None or last_hidden_state.ndim != 3:
            raise ValueError("`vision_model` output is missing 3D `last_hidden_state`.")

        # Exact match to SiglipForImageClassification.forward(): mean over patch tokens (dim=1)
        features = torch.mean(last_hidden_state, dim=1)

    if features.ndim != 2 or features.shape[1] != EXPECTED_INPUT_DIM:
        raise ValueError(
            f"Expected pooled feature dimension {EXPECTED_INPUT_DIM}, got {tuple(features.shape)}."
        )
    if not torch.isfinite(features).all():
        raise ValueError("Extracted features contain NaN or Inf values.")

    return features.detach().cpu().to(torch.float32)


def _resolve_existing_image_path(record: dict[str, Any]) -> Path:
    """Locate image path on disk without touching test files."""
    abs_path = Path(record["absolute_path"])
    if abs_path.is_file():
        return abs_path
    rel_path = PROJECT_ROOT / record["image_path"]
    if rel_path.is_file():
        return rel_path
    raise FileNotFoundError(
        f"Manifest image file not found: {record['image_path']} ({record['absolute_path']})"
    )


def _save_atomic_pt(payload: dict[str, Any], target_path: Path) -> None:
    """Save PyTorch payload atomically via temporary file rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def _inspect_existing_chunks(
    chunk_dir: Path,
    records: list[dict[str, Any]],
) -> tuple[int, list[Path]]:
    """Validate existing incremental chunks and return `(processed_count, chunk_paths)`."""
    if not chunk_dir.exists():
        return 0, []

    chunk_paths = sorted(chunk_dir.glob("chunk_*.pt"))
    processed = 0
    for chunk_path in chunk_paths:
        chunk = torch.load(chunk_path, map_location="cpu", weights_only=True)
        feats = chunk["features"]
        labels = chunk["labels"]
        abs_paths = chunk["absolute_paths"]
        if feats.ndim != 2 or feats.shape[1] != EXPECTED_INPUT_DIM:
            raise ValueError(f"Corrupted chunk feature shape in {chunk_path}: {tuple(feats.shape)}.")
        n_chunk = feats.shape[0]
        expected_slice = records[processed : processed + n_chunk]
        if len(expected_slice) != n_chunk:
            raise ValueError(f"Chunk {chunk_path} exceeds manifest length.")
        if [r["absolute_path"] for r in expected_slice] != list(abs_paths):
            raise ValueError(f"Chunk {chunk_path} paths do not match manifest order.")
        if [r["label_id"] for r in expected_slice] != labels.tolist():
            raise ValueError(f"Chunk {chunk_path} labels do not match manifest labels.")
        processed += n_chunk

    return processed, chunk_paths


def extract_split_features(
    split_name: str,
    records: list[dict[str, Any]],
    vision_model: Any,
    processor: Any,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = False,
    show_progress: bool = True,
) -> Path:
    """Incrementally extract and cache frozen 768-D embeddings for one split."""
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(
            f"batch_size must be between 1 and {MAX_BATCH_SIZE} for CPU safety, got {batch_size}."
        )

    cache_root = Path(cache_dir)
    final_cache_path = cache_root / f"{split_name}_features.pt"
    meta_json_path = cache_root / f"{split_name}_cache_metadata.json"
    chunk_dir = cache_root / f"{split_name}_chunks"

    # Never delete or overwrite existing final caches automatically
    if final_cache_path.exists():
        if resume:
            existing = torch.load(final_cache_path, map_location="cpu", weights_only=True)
            if (
                existing["features"].shape == (len(records), EXPECTED_INPUT_DIM)
                and list(existing["absolute_paths"]) == [r["absolute_path"] for r in records]
                and existing["labels"].tolist() == [r["label_id"] for r in records]
            ):
                return final_cache_path
        raise FileExistsError(
            f"Existing cache found at '{final_cache_path}'. Refusing to delete or overwrite automatically."
        )

    processed_count, existing_chunks = _inspect_existing_chunks(chunk_dir, records)
    if processed_count > 0 and not resume:
        raise FileExistsError(
            f"Found {len(existing_chunks)} partial chunks ({processed_count}/{len(records)} items) in "
            f"'{chunk_dir}'. Refusing to delete; re-run with `--resume` to continue."
        )

    chunk_dir.mkdir(parents=True, exist_ok=True)
    next_chunk_idx = len(existing_chunks)

    indices = list(range(processed_count, len(records), batch_size))
    iterator = (
        tqdm(indices, desc=f"Extracting {split_name} features (CPU)", unit="batch")
        if show_progress
        else indices
    )

    for start in iterator:
        batch_records = records[start : start + batch_size]
        pil_images: list[Image.Image] = []
        try:
            for rec in batch_records:
                img_path = _resolve_existing_image_path(rec)
                with Image.open(img_path) as img:
                    img.load()
                    pil_images.append(ImageOps.exif_transpose(img).convert("RGB"))

            encoded = processor(images=pil_images, return_tensors="pt")
            pixel_values = encoded["pixel_values"].to("cpu")
        finally:
            for im in pil_images:
                im.close()
            del pil_images

        batch_features = extract_mean_pooled_batch(vision_model, pixel_values)
        del encoded, pixel_values

        chunk_payload = {
            "features": batch_features,
            "labels": torch.tensor([r["label_id"] for r in batch_records], dtype=torch.long),
            "image_paths": [r["image_path"] for r in batch_records],
            "absolute_paths": [r["absolute_path"] for r in batch_records],
        }
        chunk_path = chunk_dir / f"chunk_{next_chunk_idx:05d}.pt"
        _save_atomic_pt(chunk_payload, chunk_path)
        next_chunk_idx += 1

        del batch_features, chunk_payload
        gc.collect()

    # Assemble validated incremental chunks into single consolidated cache
    all_chunk_paths = sorted(chunk_dir.glob("chunk_*.pt"))
    feature_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    rel_paths: list[str] = []
    abs_paths: list[str] = []

    for cp in all_chunk_paths:
        chunk = torch.load(cp, map_location="cpu", weights_only=True)
        feature_parts.append(chunk["features"])
        label_parts.append(chunk["labels"])
        rel_paths.extend(chunk["image_paths"])
        abs_paths.extend(chunk["absolute_paths"])

    all_features = torch.cat(feature_parts, dim=0)
    all_labels = torch.cat(label_parts, dim=0)

    if all_features.shape != (len(records), EXPECTED_INPUT_DIM):
        raise ValueError(
            f"Consolidated feature shape {tuple(all_features.shape)} != {(len(records), EXPECTED_INPUT_DIM)}."
        )
    if all_labels.tolist() != [r["label_id"] for r in records]:
        raise ValueError("Consolidated labels do not match manifest order.")
    if abs_paths != [r["absolute_path"] for r in records]:
        raise ValueError("Consolidated paths do not match manifest order.")

    consolidated_payload = {
        "features": all_features,
        "labels": all_labels,
        "image_paths": rel_paths,
        "absolute_paths": abs_paths,
        "label_names": [r["label_name"] for r in records],
        "id2label": dict(FIVE_CLASS_ID2LABEL),
        "model_id": MODEL_ID,
        "pooling": "mean_last_hidden_state",
        "feature_dim": EXPECTED_INPUT_DIM,
        "split": split_name,
    }
    _save_atomic_pt(consolidated_payload, final_cache_path)

    class_counts = {
        label_name: sum(1 for r in records if r["label_name"] == label_name)
        for label_name in FIVE_CLASS_ID2LABEL.values()
    }
    metadata = {
        "split": split_name,
        "num_samples": len(records),
        "feature_dim": EXPECTED_INPUT_DIM,
        "class_counts": class_counts,
        "id2label": {str(k): v for k, v in FIVE_CLASS_ID2LABEL.items()},
        "model_id": MODEL_ID,
        "pooling": "torch.mean(vision_model(pixel_values).last_hidden_state, dim=1)",
        "batch_size": batch_size,
        "cache_file": str(final_cache_path),
    }
    meta_json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return final_cache_path


def run_feature_extraction(
    train_manifest: Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path = DEFAULT_VAL_MANIFEST,
    test_csv_path: Path | None = DEFAULT_TEST_CSV,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_CPU_THREADS,
    resume: bool = False,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Path]:
    """Run leak-checked, memory-safe CPU feature extraction for train and validation manifests."""
    configure_cpu_threads(num_threads)
    check_system_memory()

    train_records = load_manifest_records(Path(train_manifest), expected_split="train")
    val_records = load_manifest_records(Path(val_manifest), expected_split="validation")
    test_paths = load_test_exclusion_paths(Path(test_csv_path)) if test_csv_path else None
    validate_manifests_disjoint(train_records, val_records, test_paths=test_paths)

    model, processor, _ = load_model(model_id=model_id, device="cpu")
    vision_model = prepare_frozen_vision_backbone(model)

    train_cache = extract_split_features(
        split_name="train",
        records=train_records,
        vision_model=vision_model,
        processor=processor,
        cache_dir=Path(cache_dir),
        batch_size=batch_size,
        resume=resume,
        show_progress=show_progress,
    )
    val_cache = extract_split_features(
        split_name="validation",
        records=val_records,
        vision_model=vision_model,
        processor=processor,
        cache_dir=Path(cache_dir),
        batch_size=batch_size,
        resume=resume,
        show_progress=show_progress,
    )

    return {
        "train_cache": train_cache,
        "validation_cache": val_cache,
    }


def select_stratified_pilot_records(
    records: list[dict[str, Any]],
    per_class_count: int,
    seed: int = DEFAULT_PILOT_SEED,
) -> list[dict[str, Any]]:
    """Deterministically sample `per_class_count` records per class across all 5 classes."""
    if per_class_count <= 0:
        raise ValueError(f"per_class_count must be positive, got {per_class_count}.")

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for class_id in sorted(FIVE_CLASS_ID2LABEL.keys()):
        label_name = FIVE_CLASS_ID2LABEL[class_id]
        class_records = sorted(
            (r for r in records if r["label_name"] == label_name),
            key=lambda r: r["absolute_path"],
        )
        if len(class_records) < per_class_count:
            raise ValueError(
                f"Class '{label_name}' has only {len(class_records)} records, "
                f"fewer than requested pilot count {per_class_count}."
            )
        chosen = rng.sample(class_records, k=per_class_count)
        chosen.sort(key=lambda r: r["absolute_path"])
        sampled.extend(chosen)

    return sampled


def validate_pilot_caches(
    pilot_cache_dir: Path,
    expected_train_records: list[dict[str, Any]],
    expected_val_records: list[dict[str, Any]],
    test_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Validate pilot feature caches, incremental chunks, dimensions, labels, and isolation."""
    checks: dict[str, dict[str, Any]] = {}
    train_pt = pilot_cache_dir / "train_features.pt"
    val_pt = pilot_cache_dir / "validation_features.pt"

    train_bundle = torch.load(train_pt, map_location="cpu", weights_only=True)
    val_bundle = torch.load(val_pt, map_location="cpu", weights_only=True)

    train_feats = train_bundle["features"]
    val_feats = val_bundle["features"]
    train_labels = train_bundle["labels"].tolist()
    val_labels = val_bundle["labels"].tolist()
    train_abs = list(train_bundle["absolute_paths"])
    val_abs = list(val_bundle["absolute_paths"])

    checks["total_images_70"] = {
        "passed": (train_feats.shape[0] + val_feats.shape[0]) == 70,
        "detail": f"train={train_feats.shape[0]} + val={val_feats.shape[0]} = {train_feats.shape[0] + val_feats.shape[0]}",
    }
    checks["train_shape_50x768"] = {
        "passed": tuple(train_feats.shape) == (len(expected_train_records), EXPECTED_INPUT_DIM)
        and len(expected_train_records) == 50,
        "detail": f"{tuple(train_feats.shape)}",
    }
    checks["val_shape_20x768"] = {
        "passed": tuple(val_feats.shape) == (len(expected_val_records), EXPECTED_INPUT_DIM)
        and len(expected_val_records) == 20,
        "detail": f"{tuple(val_feats.shape)}",
    }
    checks["labels_match_manifests"] = {
        "passed": (
            train_labels == [r["label_id"] for r in expected_train_records]
            and val_labels == [r["label_id"] for r in expected_val_records]
        ),
        "detail": "Exact label match on both splits",
    }
    checks["all_five_classes_represented"] = {
        "passed": (
            set(train_labels) == set(FIVE_CLASS_ID2LABEL.keys())
            and set(val_labels) == set(FIVE_CLASS_ID2LABEL.keys())
        ),
        "detail": (
            f"train_classes={dict(sorted(Counter(train_labels).items()))}, "
            f"val_classes={dict(sorted(Counter(val_labels).items()))}"
        ),
    }
    all_abs = train_abs + val_abs
    checks["no_duplicate_paths"] = {
        "passed": len(all_abs) == len(set(all_abs)),
        "detail": f"unique={len(set(all_abs))}/{len(all_abs)}",
    }
    test_overlap = set(all_abs) & test_paths if test_paths else set()
    checks["no_test_paths_present"] = {
        "passed": len(test_overlap) == 0,
        "detail": f"overlap={len(test_overlap)}",
    }
    checks["no_nan_or_inf"] = {
        "passed": bool(torch.isfinite(train_feats).all() and torch.isfinite(val_feats).all()),
        "detail": "All tensor values finite",
    }

    # Verify every incremental chunk loads cleanly and matches split counts
    train_chunks = sorted((pilot_cache_dir / "train_chunks").glob("chunk_*.pt"))
    val_chunks = sorted((pilot_cache_dir / "validation_chunks").glob("chunk_*.pt"))
    chunk_train_total = sum(
        int(torch.load(cp, map_location="cpu", weights_only=True)["features"].shape[0])
        for cp in train_chunks
    )
    chunk_val_total = sum(
        int(torch.load(cp, map_location="cpu", weights_only=True)["features"].shape[0])
        for cp in val_chunks
    )
    checks["all_chunks_loadable"] = {
        "passed": (
            len(train_chunks) > 0
            and len(val_chunks) > 0
            and chunk_train_total == train_feats.shape[0]
            and chunk_val_total == val_feats.shape[0]
        ),
        "detail": (
            f"train_chunks={len(train_chunks)} ({chunk_train_total} imgs), "
            f"val_chunks={len(val_chunks)} ({chunk_val_total} imgs)"
        ),
    }

    all_passed = all(item["passed"] for item in checks.values())
    if not all_passed:
        failed = [k for k, v in checks.items() if not v["passed"]]
        raise AssertionError(f"Pilot cache validation failed: {failed}")

    return {
        "all_passed": all_passed,
        "checks": checks,
        "train_shape": tuple(train_feats.shape),
        "val_shape": tuple(val_feats.shape),
        "train_class_counts": {
            FIVE_CLASS_ID2LABEL[k]: int(v) for k, v in sorted(Counter(train_labels).items())
        },
        "val_class_counts": {
            FIVE_CLASS_ID2LABEL[k]: int(v) for k, v in sorted(Counter(val_labels).items())
        },
    }


def format_pilot_report(
    seed: int,
    batch_size: int,
    num_threads: int,
    pilot_cache_dir: Path,
    ram_before_model_gb: float | None,
    ram_after_model_gb: float | None,
    ram_after_extraction_gb: float | None,
    peak_rss_mb: float | None,
    elapsed_seconds: float | None,
    total_images: int,
    validation_summary: dict[str, Any] | None,
    warnings_list: list[str],
    abort_reason: str | None = None,
) -> str:
    """Format `training/pilot_cache/pilot_report.txt`."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 4, Step 4: Controlled CPU Feature Extraction Pilot Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Pilot Configuration")
    lines.append("-" * 78)
    lines.append(f"Pilot Cache Directory: {pilot_cache_dir}")
    lines.append(f"Seed: {seed}")
    lines.append(f"Batch Size: {batch_size}")
    lines.append(f"CPU Threads: {num_threads}")
    lines.append("Backbone Mode: Frozen (`requires_grad=False`, `.eval()`, `torch.inference_mode()`)")
    lines.append("Pooling: `torch.mean(vision_model(pixel_values).last_hidden_state, dim=1)`")
    lines.append("")

    if abort_reason:
        lines.append("STATUS: ABORTED BEFORE MODEL LOADING")
        lines.append(f"Reason: {abort_reason}")
        lines.append(
            f"Available System RAM Before Model Load: "
            f"{f'{ram_before_model_gb:.2f} GB' if ram_before_model_gb is not None else 'Unavailable'}"
        )
        lines.append("")
        return "\n".join(lines)

    lines.append("2. Sample Counts & Feature Shapes")
    lines.append("-" * 78)
    if validation_summary:
        lines.append(f"Total Images Processed: {total_images}")
        lines.append(f"Training Features Shape: {validation_summary['train_shape']}")
        lines.append(f"Validation Features Shape: {validation_summary['val_shape']}")
        lines.append(f"Training Per-Class Counts: {validation_summary['train_class_counts']}")
        lines.append(f"Validation Per-Class Counts: {validation_summary['val_class_counts']}")
    lines.append("")

    lines.append("3. Timing & Throughput")
    lines.append("-" * 78)
    if elapsed_seconds is not None and elapsed_seconds > 0:
        ips = total_images / elapsed_seconds
        lines.append(f"Extraction Duration: {elapsed_seconds:.2f} s")
        lines.append(f"Throughput: {ips:.3f} images/sec ({(elapsed_seconds / total_images) * 1000.0:.2f} ms/img)")
    lines.append("")

    lines.append("4. Memory Monitoring")
    lines.append("-" * 78)
    lines.append(
        f"Available RAM Before Model Load:  "
        f"{f'{ram_before_model_gb:.2f} GB' if ram_before_model_gb is not None else 'Unavailable'}"
    )
    lines.append(
        f"Available RAM After Model Load:   "
        f"{f'{ram_after_model_gb:.2f} GB' if ram_after_model_gb is not None else 'Unavailable'}"
    )
    lines.append(
        f"Available RAM After Extraction:   "
        f"{f'{ram_after_extraction_gb:.2f} GB' if ram_after_extraction_gb is not None else 'Unavailable'}"
    )
    lines.append(
        f"Peak Process RSS During Run:      "
        f"{f'{peak_rss_mb:.2f} MB' if peak_rss_mb is not None else 'Unavailable'}"
    )
    lines.append("")

    lines.append("5. Cache Validation Results")
    lines.append("-" * 78)
    if validation_summary:
        lines.append(f"Overall Validation Status: {'PASS' if validation_summary['all_passed'] else 'FAIL'}")
        for check_name, info in validation_summary["checks"].items():
            status = "PASS" if info["passed"] else "FAIL"
            lines.append(f"  - [{status}] {check_name}: {info['detail']}")
    lines.append("")

    lines.append("6. Warnings & Errors")
    lines.append("-" * 78)
    if warnings_list:
        for w in warnings_list:
            lines.append(f"  - {w}")
    else:
        lines.append("  None")
    lines.append("")
    return "\n".join(lines)


def run_pilot_feature_extraction(
    train_manifest: Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path = DEFAULT_VAL_MANIFEST,
    test_csv_path: Path | None = DEFAULT_TEST_CSV,
    pilot_cache_dir: Path = DEFAULT_PILOT_CACHE_DIR,
    production_cache_dir: Path = DEFAULT_CACHE_DIR,
    train_per_class: int = DEFAULT_PILOT_TRAIN_PER_CLASS,
    val_per_class: int = DEFAULT_PILOT_VAL_PER_CLASS,
    seed: int = DEFAULT_PILOT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_CPU_THREADS,
    min_ram_gb: float = DEFAULT_MIN_AVAILABLE_RAM_GB,
    resume: bool = False,
    show_progress: bool = True,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run the controlled 70-image CPU feature extraction pilot in `pilot_cache_dir`."""
    pilot_root = Path(pilot_cache_dir)
    if pilot_root.resolve() == Path(production_cache_dir).resolve():
        raise ValueError(
            "Pilot cache directory must be separate from production `training/cache/`."
        )

    configure_cpu_threads(num_threads)
    pilot_root.mkdir(parents=True, exist_ok=True)
    report_path = pilot_root / "pilot_report.txt"

    # Memory safety gate BEFORE loading model weights
    ram_before_model = get_available_ram_gb()
    if ram_before_model is not None and ram_before_model < min_ram_gb:
        reason = (
            f"Available system RAM ({ram_before_model:.2f} GB) is below the safety threshold "
            f"({min_ram_gb:.2f} GB). Stopping pilot before loading model weights."
        )
        abort_text = format_pilot_report(
            seed=seed,
            batch_size=batch_size,
            num_threads=num_threads,
            pilot_cache_dir=pilot_root,
            ram_before_model_gb=ram_before_model,
            ram_after_model_gb=None,
            ram_after_extraction_gb=None,
            peak_rss_mb=None,
            elapsed_seconds=None,
            total_images=0,
            validation_summary=None,
            warnings_list=[reason],
            abort_reason=reason,
        )
        report_path.write_text(abort_text, encoding="utf-8")
        raise InsufficientMemoryError(reason)

    train_all = load_manifest_records(Path(train_manifest), expected_split="train")
    val_all = load_manifest_records(Path(val_manifest), expected_split="validation")
    test_paths = load_test_exclusion_paths(Path(test_csv_path)) if test_csv_path else None
    validate_manifests_disjoint(train_all, val_all, test_paths=test_paths)

    pilot_train = select_stratified_pilot_records(train_all, per_class_count=train_per_class, seed=seed)
    pilot_val = select_stratified_pilot_records(val_all, per_class_count=val_per_class, seed=seed)
    validate_manifests_disjoint(pilot_train, pilot_val, test_paths=test_paths)

    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        model, processor, _ = load_model(model_id=model_id, device="cpu")
        vision_model = prepare_frozen_vision_backbone(model)
        ram_after_model = get_available_ram_gb()

        t0 = time.perf_counter()
        train_cache = extract_split_features(
            split_name="train",
            records=pilot_train,
            vision_model=vision_model,
            processor=processor,
            cache_dir=pilot_root,
            batch_size=batch_size,
            resume=resume,
            show_progress=show_progress,
        )
        val_cache = extract_split_features(
            split_name="validation",
            records=pilot_val,
            vision_model=vision_model,
            processor=processor,
            cache_dir=pilot_root,
            batch_size=batch_size,
            resume=resume,
            show_progress=show_progress,
        )
        elapsed_s = time.perf_counter() - t0

        for item in w_list:
            captured_warnings.append(f"{item.category.__name__}: {item.message}")

    ram_after_extraction = get_available_ram_gb()
    _, peak_rss_mb = get_process_memory_mb()

    validation_summary = validate_pilot_caches(
        pilot_cache_dir=pilot_root,
        expected_train_records=pilot_train,
        expected_val_records=pilot_val,
        test_paths=test_paths,
    )

    total_images = len(pilot_train) + len(pilot_val)
    report_text = format_pilot_report(
        seed=seed,
        batch_size=batch_size,
        num_threads=num_threads,
        pilot_cache_dir=pilot_root,
        ram_before_model_gb=ram_before_model,
        ram_after_model_gb=ram_after_model,
        ram_after_extraction_gb=ram_after_extraction,
        peak_rss_mb=peak_rss_mb,
        elapsed_seconds=elapsed_s,
        total_images=total_images,
        validation_summary=validation_summary,
        warnings_list=captured_warnings,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "train_cache": train_cache,
        "validation_cache": val_cache,
        "pilot_report": report_path,
        "elapsed_seconds": elapsed_s,
        "images_per_sec": total_images / elapsed_s if elapsed_s > 0 else 0.0,
        "ram_before_model_gb": ram_before_model,
        "ram_after_model_gb": ram_after_model,
        "ram_after_extraction_gb": ram_after_extraction,
        "peak_rss_mb": peak_rss_mb,
        "validation_summary": validation_summary,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for feature extraction."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 4): Incremental CPU feature extraction using frozen SigLIP backbone."
    )
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_CPU_THREADS)
    parser.add_argument("--seed", type=int, default=DEFAULT_PILOT_SEED)
    parser.add_argument("--pilot", action="store_true", help="Run controlled 70-image stratified pilot.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing partial chunks.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    if args.pilot:
        target_cache = args.cache_dir if args.cache_dir is not None else DEFAULT_PILOT_CACHE_DIR
        try:
            outputs = run_pilot_feature_extraction(
                train_manifest=args.train_manifest,
                val_manifest=args.val_manifest,
                test_csv_path=args.test_csv,
                pilot_cache_dir=target_cache,
                seed=args.seed,
                batch_size=args.batch_size,
                num_threads=args.num_threads,
                resume=args.resume,
                show_progress=not args.no_progress,
            )
        except InsufficientMemoryError as exc:
            print(f"Pilot aborted safely: {exc}", file=sys.stderr)
            return 1
        print(outputs["pilot_report"].read_text(encoding="utf-8"))
        return 0

    target_cache = args.cache_dir if args.cache_dir is not None else DEFAULT_CACHE_DIR
    outputs = run_feature_extraction(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_csv_path=args.test_csv,
        cache_dir=target_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        resume=args.resume,
        show_progress=not args.no_progress,
    )
    for k, v in outputs.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
