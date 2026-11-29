"""Phase 4, Step 1: Training Dataset Readiness Audit for SmartWaste AI.

Audits the local UCI RealWaste dataset, strictly excludes the 500 held-out test
images in `evaluation/results/five_class_predictions.csv` using normalized
absolute paths, checks for exact (SHA-256) and perceptual (64-bit dHash)
duplicates across both candidate-vs-candidate and test-vs-candidate pairs, and
produces a reproducible group-aware stratified 80:20 train/validation manifest.

Does NOT modify model weights, run inference, alter existing evaluation CSVs,
or delete/modify any dataset images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "realwaste"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_TEST_CSV = DEFAULT_RESULTS_DIR / "five_class_predictions.csv"
DEFAULT_RANDOM_STATE = 42
DEFAULT_DHASH_THRESHOLD = 4
IGNORED_FILENAMES = {".ds_store", "thumbs.db", "desktop.ini"}

FIVE_MATERIAL_FOLDERS = {
    "Cardboard": "cardboard",
    "Glass": "glass",
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
}

EXCLUDED_FOLDERS = {
    "Miscellaneous Trash": "excluded_residual_category",
    "Food Organics": "excluded_ood_category",
    "Textile Trash": "excluded_ood_category",
    "Vegetation": "excluded_ood_category",
}

INVENTORY_COLUMNS = [
    "category_folder",
    "mapped_material_class",
    "inclusion_status",
    "total_files",
    "readable_images",
    "unreadable_images",
    "formats",
    "min_width",
    "max_width",
    "min_height",
    "max_height",
    "common_dimensions",
    "min_aspect_ratio",
    "max_aspect_ratio",
    "mean_aspect_ratio",
    "held_out_test_excluded",
    "raw_candidate_count",
]

DUPLICATE_AUDIT_COLUMNS = [
    "scope",
    "duplicate_type",
    "hamming_distance",
    "same_class",
    "cosine_similarity_16x16",
    "image_a_path",
    "image_a_abs_path",
    "image_a_class",
    "image_a_role",
    "image_b_path",
    "image_b_abs_path",
    "image_b_class",
    "image_b_role",
    "sha256_match",
    "review_note",
]

SPLIT_SUMMARY_COLUMNS = [
    "class_label",
    "readable_images",
    "held_out_test_excluded",
    "raw_candidates",
    "quarantined_test_near_duplicates",
    "usable_candidates",
    "train_count",
    "validation_count",
    "train_ratio",
    "validation_ratio",
]

MANIFEST_COLUMNS = [
    "image_path",
    "absolute_path",
    "label",
    "original_category",
    "split",
    "group_id",
    "sha256",
]


def normalize_abs_path(path: Path) -> str:
    """Return a canonical, case-normalized absolute path string for exact comparison."""
    return os.path.normcase(str(path.resolve()))


def _format_rel_path(path: Path, root: Path) -> str:
    """Return a clean POSIX path relative to `root` when possible."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 digest of file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash_64(rgb_image: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale luminance)."""
    gray = rgb_image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for bit in diff:
        value = (value << 1) | int(bit)
    return value


def compute_tiny_rgb_vec(rgb_image: Image.Image) -> np.ndarray:
    """Compute L2-normalized 16x16 RGB vector for auxiliary pair inspection."""
    tiny = rgb_image.resize((16, 16), Image.Resampling.LANCZOS)
    vec = np.asarray(tiny, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(vec))
    return vec / (norm + 1e-8)


def find_all_category_folders(dataset_dir: Path) -> dict[str, Path]:
    """Locate all 9 expected RealWaste folders under `dataset_dir`."""
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    expected_names = list(FIVE_MATERIAL_FOLDERS.keys()) + list(EXCLUDED_FOLDERS.keys())
    all_dirs = [p for p in root.rglob("*") if p.is_dir()]
    resolved: dict[str, Path] = {}

    for name in expected_names:
        matches = [d for d in all_dirs if d.name == name]
        if not matches:
            matches = [d for d in all_dirs if d.name.lower() == name.lower()]
        if not matches:
            raise FileNotFoundError(f"Missing category folder '{name}' under '{root}'.")
        if len(matches) > 1:
            raise ValueError(f"Multiple folders named '{name}' found under '{root}': {matches}")
        resolved[name] = matches[0]
    return resolved


def load_held_out_test_paths(
    test_csv_path: Path,
    dataset_dir: Path,
) -> dict[str, dict[str, str]]:
    """Load the 500 held-out test image paths normalized to canonical absolute paths."""
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Held-out test CSV not found: {test_csv_path}")

    dataset_root = Path(dataset_dir)
    test_records: dict[str, dict[str, str]] = {}
    with test_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Held-out test CSV is empty: {test_csv_path}")

    for row in rows:
        raw_rel = str(row["image_path"])
        candidate = Path(raw_rel)
        if candidate.is_file():
            resolved = candidate
        elif (dataset_root / candidate).is_file():
            resolved = dataset_root / candidate
        elif (PROJECT_ROOT / candidate).is_file():
            resolved = PROJECT_ROOT / candidate
        else:
            raise FileNotFoundError(
                f"Held-out test image '{raw_rel}' could not be resolved under '{dataset_root}'."
            )
        norm_abs = normalize_abs_path(resolved)
        test_records[norm_abs] = {
            "raw_image_path": raw_rel,
            "true_label": str(row["true_label"]).strip().lower(),
        }

    return test_records


def scan_realwaste_dataset(
    dataset_dir: Path,
    test_records: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Scan all 9 RealWaste categories for inventory, readability, and 5-class records."""
    dataset_root = Path(dataset_dir)
    folders = find_all_category_folders(dataset_root)

    inventory_rows: list[dict[str, Any]] = []
    five_class_items: list[dict[str, Any]] = []
    unreadable_records: list[dict[str, str]] = []

    ordered_folders = list(FIVE_MATERIAL_FOLDERS.keys()) + list(EXCLUDED_FOLDERS.keys())
    for folder_name in ordered_folders:
        folder_path = folders[folder_name]
        is_material = folder_name in FIVE_MATERIAL_FOLDERS
        mapped_class = (
            FIVE_MATERIAL_FOLDERS[folder_name]
            if is_material
            else EXCLUDED_FOLDERS[folder_name]
        )
        inclusion_status = "included_5_class_pool" if is_material else "excluded_from_training"

        files = sorted(
            (
                p
                for p in folder_path.rglob("*")
                if p.is_file() and p.name.lower() not in IGNORED_FILENAMES
            ),
            key=lambda p: _format_rel_path(p, dataset_root),
        )

        format_counts: Counter[str] = Counter()
        dim_counts: Counter[str] = Counter()
        widths: list[int] = []
        heights: list[int] = []
        aspect_ratios: list[float] = []
        readable_count = 0
        unreadable_count = 0
        test_excluded_count = 0
        raw_candidate_count = 0

        for file_path in files:
            norm_abs = normalize_abs_path(file_path)
            try:
                with Image.open(file_path) as img:
                    img.load()
                    img_format = str(img.format or "UNKNOWN")
                    rgb = ImageOps.exif_transpose(img).convert("RGB")
                    w, h = rgb.size
                    if w <= 0 or h <= 0:
                        raise ValueError(f"Invalid zero dimensions {(w, h)}")

                    readable_count += 1
                    format_counts[img_format] += 1
                    dim_counts[f"{w}x{h}"] += 1
                    widths.append(w)
                    heights.append(h)
                    aspect_ratios.append(w / h)

                    if is_material:
                        is_test = norm_abs in test_records
                        if is_test:
                            test_excluded_count += 1
                        else:
                            raw_candidate_count += 1

                        five_class_items.append(
                            {
                                "abs_path": norm_abs,
                                "resolved_path": file_path.resolve(),
                                "rel_to_dataset": _format_rel_path(file_path, dataset_root),
                                "rel_to_project": _format_rel_path(file_path, PROJECT_ROOT),
                                "original_category": folder_name,
                                "label": mapped_class,
                                "role": "held_out_test" if is_test else "candidate",
                                "sha256": compute_sha256(file_path),
                                "dhash": compute_dhash_64(rgb),
                                "tiny_vec": compute_tiny_rgb_vec(rgb),
                            }
                        )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable_count += 1
                unreadable_records.append(
                    {
                        "category": folder_name,
                        "image_path": _format_rel_path(file_path, dataset_root),
                        "error": str(exc),
                    }
                )

        common_dims_str = "; ".join(
            f"{dim} ({cnt})" for dim, cnt in dim_counts.most_common(3)
        )
        formats_str = "; ".join(
            f"{fmt} ({cnt})" for fmt, cnt in format_counts.most_common()
        )

        inventory_rows.append(
            {
                "category_folder": folder_name,
                "mapped_material_class": mapped_class,
                "inclusion_status": inclusion_status,
                "total_files": len(files),
                "readable_images": readable_count,
                "unreadable_images": unreadable_count,
                "formats": formats_str,
                "min_width": min(widths) if widths else 0,
                "max_width": max(widths) if widths else 0,
                "min_height": min(heights) if heights else 0,
                "max_height": max(heights) if heights else 0,
                "common_dimensions": common_dims_str,
                "min_aspect_ratio": round(min(aspect_ratios), 4) if aspect_ratios else 0.0,
                "max_aspect_ratio": round(max(aspect_ratios), 4) if aspect_ratios else 0.0,
                "mean_aspect_ratio": round(statistics.mean(aspect_ratios), 4) if aspect_ratios else 0.0,
                "held_out_test_excluded": test_excluded_count,
                "raw_candidate_count": raw_candidate_count,
            }
        )

    return inventory_rows, five_class_items, unreadable_records


def detect_duplicates_and_groups(
    five_class_items: list[dict[str, Any]],
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[str, int], set[str], dict[str, Any]]:
    """Detect exact SHA-256 and perceptual dHash duplicates across candidate and test items.

    Returns:
        - `duplicate_rows`: suspicious pairs (`candidate_vs_candidate` and `test_vs_candidate`)
        - `candidate_groups`: `{abs_path: group_id}` connected components among candidates
        - `quarantined_candidate_paths`: candidate paths that are exact or same-class
          near-duplicates of held-out test images
        - `stats`: summary counts for reporting
    """
    n = len(five_class_items)
    if n == 0:
        return [], {}, set(), {"exact_pairs": 0, "near_pairs": 0}

    hashes = np.array([item["dhash"] for item in five_class_items], dtype=np.uint64)
    duplicate_rows: list[dict[str, Any]] = []
    candidate_indices = [idx for idx, item in enumerate(five_class_items) if item["role"] == "candidate"]

    # Union-Find over candidate indices only (to keep related candidates in the same split)
    parent = {idx: idx for idx in candidate_indices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    quarantined_candidate_paths: set[str] = set()
    exact_cand_pairs = 0
    exact_test_pairs = 0
    near_cand_pairs = 0
    near_test_pairs = 0

    for i in range(n):
        item_a = five_class_items[i]
        xor = hashes[i] ^ hashes[i + 1 :]
        if xor.size == 0:
            continue
        distances = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)

        for offset in range(len(distances)):
            j = i + 1 + offset
            item_b = five_class_items[j]
            # Skip test-vs-test pairs since both are already held out
            if item_a["role"] == "held_out_test" and item_b["role"] == "held_out_test":
                continue

            sha_match = item_a["sha256"] == item_b["sha256"]
            hamming_dist = int(distances[offset])
            if not sha_match and hamming_dist > dhash_threshold:
                continue

            is_test_pair = (
                item_a["role"] == "held_out_test" or item_b["role"] == "held_out_test"
            )
            scope = "test_vs_candidate" if is_test_pair else "candidate_vs_candidate"
            dup_type = "exact_sha256" if sha_match else "near_duplicate_dhash"
            same_class = item_a["label"] == item_b["label"]
            cosine_sim = float(np.dot(item_a["tiny_vec"], item_b["tiny_vec"]))

            if scope == "candidate_vs_candidate":
                if sha_match:
                    exact_cand_pairs += 1
                else:
                    near_cand_pairs += 1
                union(i, j)
                review_note = (
                    "Exact file duplicate in candidate pool; grouped into same split."
                    if sha_match
                    else (
                        "Same-class near-duplicate candidate pair; grouped into same split for manual review."
                        if same_class
                        else "Cross-class perceptual match (possible shared background); grouped into same split for manual review."
                    )
                )
            else:
                if sha_match:
                    exact_test_pairs += 1
                else:
                    near_test_pairs += 1

                cand_item = item_a if item_a["role"] == "candidate" else item_b
                if sha_match or same_class:
                    quarantined_candidate_paths.add(cand_item["abs_path"])
                    review_note = (
                        "Exact/same-class near-duplicate of held-out test image; "
                        "candidate quarantined from train/val manifests to prevent leakage."
                    )
                else:
                    review_note = (
                        "Cross-class perceptual match with held-out test image (likely background coincidence); "
                        "flagged for manual review."
                    )

            duplicate_rows.append(
                {
                    "scope": scope,
                    "duplicate_type": dup_type,
                    "hamming_distance": hamming_dist,
                    "same_class": same_class,
                    "cosine_similarity_16x16": round(cosine_sim, 4),
                    "image_a_path": item_a["rel_to_dataset"],
                    "image_a_abs_path": item_a["abs_path"],
                    "image_a_class": item_a["label"],
                    "image_a_role": item_a["role"],
                    "image_b_path": item_b["rel_to_dataset"],
                    "image_b_abs_path": item_b["abs_path"],
                    "image_b_class": item_b["label"],
                    "image_b_role": item_b["role"],
                    "sha256_match": sha_match,
                    "review_note": review_note,
                }
            )

    candidate_groups = {
        five_class_items[idx]["abs_path"]: find(idx) for idx in candidate_indices
    }
    stats = {
        "exact_candidate_pairs": exact_cand_pairs,
        "exact_test_vs_candidate_pairs": exact_test_pairs,
        "near_candidate_pairs": near_cand_pairs,
        "near_test_vs_candidate_pairs": near_test_pairs,
        "total_suspicious_pairs": len(duplicate_rows),
        "quarantined_candidate_count": len(quarantined_candidate_paths),
    }
    return duplicate_rows, candidate_groups, quarantined_candidate_paths, stats


def build_group_stratified_split(
    candidate_items: list[dict[str, Any]],
    candidate_groups: dict[str, int],
    quarantined_paths: set[str],
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Produce a reproducible group-aware stratified 80:20 train/validation split.

    Excludes any candidate quarantined due to exact/same-class test-set similarity,
    and uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)`
    so no duplicate group crosses the train/validation split boundary.
    """
    usable_items = sorted(
        (item for item in candidate_items if item["abs_path"] not in quarantined_paths),
        key=lambda x: x["abs_path"],
    )
    if len(usable_items) < 5:
        raise ValueError(f"Not enough usable candidates for 5-fold 80:20 split: {len(usable_items)}.")

    labels = [item["label"] for item in usable_items]
    groups = [candidate_groups[item["abs_path"]] for item in usable_items]

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, val_idx = next(splitter.split(usable_items, labels, groups))

    train_manifest: list[dict[str, Any]] = []
    val_manifest: list[dict[str, Any]] = []

    for idx in train_idx:
        item = usable_items[int(idx)]
        train_manifest.append(
            {
                "image_path": item["rel_to_project"],
                "absolute_path": item["abs_path"],
                "label": item["label"],
                "original_category": item["original_category"],
                "split": "train",
                "group_id": candidate_groups[item["abs_path"]],
                "sha256": item["sha256"],
            }
        )

    for idx in val_idx:
        item = usable_items[int(idx)]
        val_manifest.append(
            {
                "image_path": item["rel_to_project"],
                "absolute_path": item["abs_path"],
                "label": item["label"],
                "original_category": item["original_category"],
                "split": "validation",
                "group_id": candidate_groups[item["abs_path"]],
                "sha256": item["sha256"],
            }
        )

    train_manifest.sort(key=lambda r: (r["label"], r["image_path"]))
    val_manifest.sort(key=lambda r: (r["label"], r["image_path"]))

    # Build per-class split summary
    split_summary: list[dict[str, Any]] = []
    for folder_name, label in FIVE_MATERIAL_FOLDERS.items():
        all_readable_cls = [
            item for item in candidate_items if item["label"] == label
        ]
        quarantined_cls = [
            item for item in all_readable_cls if item["abs_path"] in quarantined_paths
        ]
        usable_cls = len(all_readable_cls) - len(quarantined_cls)
        tr_cnt = sum(1 for r in train_manifest if r["label"] == label)
        va_cnt = sum(1 for r in val_manifest if r["label"] == label)
        split_summary.append(
            {
                "class_label": label,
                "readable_images": len(all_readable_cls) + 100 if False else len(all_readable_cls),  # overwritten cleanly below
                "held_out_test_excluded": 0,
                "raw_candidates": len(all_readable_cls),
                "quarantined_test_near_duplicates": len(quarantined_cls),
                "usable_candidates": usable_cls,
                "train_count": tr_cnt,
                "validation_count": va_cnt,
                "train_ratio": round(tr_cnt / usable_cls, 4) if usable_cls else 0.0,
                "validation_ratio": round(va_cnt / usable_cls, 4) if usable_cls else 0.0,
            }
        )

    return train_manifest, val_manifest, split_summary


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write dictionaries to CSV with exact column ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def format_readiness_report(
    inventory_rows: list[dict[str, Any]],
    unreadable_records: list[dict[str, str]],
    test_count: int,
    five_class_items: list[dict[str, Any]],
    duplicate_rows: list[dict[str, Any]],
    dup_stats: dict[str, Any],
    split_summary: list[dict[str, Any]],
    train_manifest: list[dict[str, Any]],
    val_manifest: list[dict[str, Any]],
    dhash_threshold: int,
    random_state: int,
) -> str:
    """Generate the comprehensive Phase 4 Step 1 dataset readiness report."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 4, Step 1: Training Dataset Readiness Audit Report")
    lines.append("=" * 76)
    lines.append("")

    lines.append("1. Dataset Inventory Summary (All 9 RealWaste Categories)")
    lines.append("-" * 76)
    for row in inventory_rows:
        lines.append(
            f"  - {row['category_folder']:<20} | status={row['inclusion_status']} | "
            f"readable={row['readable_images']}/{row['total_files']} | "
            f"formats={row['formats']} | dims={row['common_dimensions']} | "
            f"aspect={row['mean_aspect_ratio']:.4f}"
        )
    lines.append(f"Unreadable Images Detected: {len(unreadable_records)}")
    lines.append("")

    lines.append("2. Held-Out Test Set Exclusion & Leakage Verification")
    lines.append("-" * 76)
    test_paths = {item["abs_path"] for item in five_class_items if item["role"] == "held_out_test"}
    train_paths = {r["absolute_path"] for r in train_manifest}
    val_paths = {r["absolute_path"] for r in val_manifest}
    lines.append(f"Held-out test images loaded from five_class_predictions.csv: {test_count}")
    lines.append(f"Exact normalized path matches excluded from 5-class pool: {len(test_paths)}")
    lines.append(f"Overlap between held-out test set and train manifest: {len(test_paths & train_paths)}")
    lines.append(f"Overlap between held-out test set and validation manifest: {len(test_paths & val_paths)}")
    lines.append(f"Overlap between train manifest and validation manifest: {len(train_paths & val_paths)}")
    lines.append("")

    lines.append("3. Exact & Near-Duplicate Audit")
    lines.append("-" * 76)
    lines.append(f"Perceptual hash method: 64-bit dHash (Hamming threshold <= {dhash_threshold})")
    lines.append(f"Exact SHA-256 duplicates (candidate vs candidate): {dup_stats['exact_candidate_pairs']}")
    lines.append(f"Exact SHA-256 duplicates (test vs candidate):      {dup_stats['exact_test_vs_candidate_pairs']}")
    lines.append(f"Near-duplicates dHash<={dhash_threshold} (candidate vs candidate):  {dup_stats['near_candidate_pairs']}")
    lines.append(f"Near-duplicates dHash<={dhash_threshold} (test vs candidate):       {dup_stats['near_test_vs_candidate_pairs']}")
    lines.append(f"Total suspicious pairs logged in duplicate_audit.csv: {dup_stats['total_suspicious_pairs']}")
    lines.append(
        f"Candidate images quarantined due to exact/same-class test similarity: "
        f"{dup_stats['quarantined_candidate_count']}"
    )
    if duplicate_rows:
        lines.append("")
        lines.append("Flagged Pairs Requiring Manual Review:")
        for dup in duplicate_rows:
            lines.append(
                f"  - [{dup['scope']}] d={dup['hamming_distance']}, cos={dup['cosine_similarity_16x16']:.4f}, "
                f"same_class={dup['same_class']}: "
                f"{dup['image_a_path']} ({dup['image_a_role']}) <-> "
                f"{dup['image_b_path']} ({dup['image_b_role']})"
            )
    lines.append("")

    lines.append("4. Proposed 80:20 Stratified Group-Aware Train/Validation Split")
    lines.append("-" * 76)
    lines.append(f"Splitter: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={random_state})")
    lines.append(
        "Policy: Duplicate/near-duplicate candidate groups are kept within a single split; "
        "candidates matching held-out test images (exact or same-class near-duplicates) are "
        "quarantined from both train and validation manifests without deleting disk files."
    )
    lines.append("")
    total_raw = sum(r["raw_candidates"] for r in split_summary)
    total_quar = sum(r["quarantined_test_near_duplicates"] for r in split_summary)
    total_usable = sum(r["usable_candidates"] for r in split_summary)
    total_tr = sum(r["train_count"] for r in split_summary)
    total_va = sum(r["validation_count"] for r in split_summary)
    for row in split_summary:
        lines.append(
            f"  - {row['class_label']:<10} | readable={row['readable_images']} | "
            f"test_excl={row['held_out_test_excluded']} | raw_cand={row['raw_candidates']} | "
            f"quarantined={row['quarantined_test_near_duplicates']} | "
            f"usable={row['usable_candidates']} | train={row['train_count']} ({row['train_ratio']:.2%}) | "
            f"val={row['validation_count']} ({row['validation_ratio']:.2%})"
        )
    lines.append(
        f"  TOTAL       | raw_cand={total_raw} | quarantined={total_quar} | "
        f"usable={total_usable} | train={total_tr} ({total_tr / total_usable:.2%}) | "
        f"val={total_va} ({total_va / total_usable:.2%})"
    )
    lines.append("")
    lines.append("Note: `Miscellaneous Trash` (495 images), `Food Organics` (411), `Textile Trash` (318), "
                 "and `Vegetation` (436) are excluded from the 5-class training/validation manifests.")
    lines.append("Model training has NOT been started; awaiting explicit approval.")
    lines.append("")
    return "\n".join(lines)


def run_readiness_audit(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    test_csv_path: Path = DEFAULT_TEST_CSV,
    random_state: int = DEFAULT_RANDOM_STATE,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> dict[str, Any]:
    """Execute the full Phase 4 Step 1 training dataset readiness audit."""
    dataset_root = Path(dataset_dir)
    results_root = Path(results_dir)
    results_root.mkdir(parents=True, exist_ok=True)

    test_records = load_held_out_test_paths(test_csv_path, dataset_dir=dataset_root)
    inventory_rows, five_class_items, unreadable_records = scan_realwaste_dataset(
        dataset_dir=dataset_root,
        test_records=test_records,
    )

    # Verify every held-out test path was located and excluded from the 5-class pool
    excluded_test_items = [item for item in five_class_items if item["role"] == "held_out_test"]
    if len(excluded_test_items) != len(test_records):
        raise AssertionError(
            f"Expected {len(test_records)} test exclusions in 5-class dataset, found {len(excluded_test_items)}."
        )

    duplicate_rows, candidate_groups, quarantined_paths, dup_stats = detect_duplicates_and_groups(
        five_class_items=five_class_items,
        dhash_threshold=dhash_threshold,
    )

    candidate_items = [item for item in five_class_items if item["role"] == "candidate"]
    train_manifest, val_manifest, split_summary = build_group_stratified_split(
        candidate_items=candidate_items,
        candidate_groups=candidate_groups,
        quarantined_paths=quarantined_paths,
        random_state=random_state,
    )

    # Populate readable_images and held_out_test_excluded accurately from inventory_rows
    inv_by_class = {
        r["mapped_material_class"]: r
        for r in inventory_rows
        if r["inclusion_status"] == "included_5_class_pool"
    }
    for srow in split_summary:
        inv = inv_by_class[srow["class_label"]]
        srow["readable_images"] = inv["readable_images"]
        srow["held_out_test_excluded"] = inv["held_out_test_excluded"]

    # Hard leakage & group integrity assertions
    test_abs_set = set(test_records.keys())
    train_abs_set = {r["absolute_path"] for r in train_manifest}
    val_abs_set = {r["absolute_path"] for r in val_manifest}
    train_groups = {r["group_id"] for r in train_manifest}
    val_groups = {r["group_id"] for r in val_manifest}

    assert len(test_abs_set & train_abs_set) == 0, "Data leakage: test image found in train!"
    assert len(test_abs_set & val_abs_set) == 0, "Data leakage: test image found in validation!"
    assert len(train_abs_set & val_abs_set) == 0, "Overlap between train and validation!"
    assert len(train_groups & val_groups) == 0, "Duplicate group crossed train/validation split!"

    inventory_csv = results_root / "dataset_inventory.csv"
    duplicate_csv = results_root / "duplicate_audit.csv"
    split_summary_csv = results_root / "dataset_split_summary.csv"
    train_csv = results_root / "train_manifest.csv"
    val_csv = results_root / "validation_manifest.csv"
    report_txt = results_root / "dataset_readiness_report.txt"

    write_csv(inventory_rows, INVENTORY_COLUMNS, inventory_csv)
    write_csv(duplicate_rows, DUPLICATE_AUDIT_COLUMNS, duplicate_csv)
    write_csv(split_summary, SPLIT_SUMMARY_COLUMNS, split_summary_csv)
    write_csv(train_manifest, MANIFEST_COLUMNS, train_csv)
    write_csv(val_manifest, MANIFEST_COLUMNS, val_csv)

    report_text = format_readiness_report(
        inventory_rows=inventory_rows,
        unreadable_records=unreadable_records,
        test_count=len(test_records),
        five_class_items=five_class_items,
        duplicate_rows=duplicate_rows,
        dup_stats=dup_stats,
        split_summary=split_summary,
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        dhash_threshold=dhash_threshold,
        random_state=random_state,
    )
    report_txt.write_text(report_text, encoding="utf-8")

    return {
        "inventory_rows": inventory_rows,
        "duplicate_stats": dup_stats,
        "split_summary": split_summary,
        "train_count": len(train_manifest),
        "validation_count": len(val_manifest),
        "artifacts": {
            "dataset_inventory_csv": inventory_csv,
            "duplicate_audit_csv": duplicate_csv,
            "dataset_split_summary_csv": split_summary_csv,
            "train_manifest_csv": train_csv,
            "validation_manifest_csv": val_csv,
            "dataset_readiness_report_txt": report_txt,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 4 Step 1): Training dataset readiness audit."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    result = run_readiness_audit(
        dataset_dir=args.dataset_dir,
        results_dir=args.results_dir,
        test_csv_path=args.test_csv,
        random_state=args.random_state,
        dhash_threshold=args.dhash_threshold,
    )
    print(result["artifacts"]["dataset_readiness_report_txt"].read_text(encoding="utf-8"))
    for name, path in result["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
