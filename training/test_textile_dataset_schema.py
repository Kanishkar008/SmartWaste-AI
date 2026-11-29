"""Validation tests for Phase 5, Step 4 Textile Detector dataset schema and experiment plan."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCHEMA_CSV_PATH = PROJECT_ROOT / "training" / "TEXTILE_DATASET_SCHEMA.csv"
EXPERIMENT_PLAN_PATH = PROJECT_ROOT / "training" / "TEXTILE_DETECTOR_EXPERIMENT_PLAN.md"
FIVE_CLASS_CKPT_PATH = (
    PROJECT_ROOT / "training" / "outputs" / "five_class_head" / "best_five_class_head.pt"
)
LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "ood_detection" / "locked_thresholds.json"
)
SANITIZED_LOCKED_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evaluation" / "results" / "release_sanitized" / "locked_thresholds.json"
)
EXPECTED_FIVE_CLASS_CKPT_SHA256 = (
    "ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64"
)

REQUIRED_SCHEMA_COLUMNS = [
    "image_path",
    "binary_label",
    "material_subtype",
    "collection_site",
    "background_type",
    "lighting",
    "is_mixed",
    "annotation_status",
    "annotator_id",
]

ALLOWED_BINARY_LABELS = {"textile", "non_textile", "ambiguous_review"}
TEXTILE_SUBTYPES = {
    "cotton_garment",
    "synthetic_garment",
    "towel_rag",
    "nonwoven_mask_wipe",
    "woven_pp_sack",
    "tarpaulin",
    "fabric_glove",
    "mixed_soiled_textile",
}
NON_TEXTILE_SUBTYPES = {
    "crumpled_wet_paper",
    "plastic_bag_film",
    "metal_foil",
    "cardboard",
    "glass",
    "food_organics",
    "vegetation",
    "other_hard_negative",
}
AMBIGUOUS_SUBTYPES = {"composite_ambiguous"}
ALLOWED_BACKGROUNDS = {
    "concrete",
    "conveyor_belt",
    "sorting_bin",
    "soil_grass",
    "wood_table",
    "mixed_pile",
    "other",
}
ALLOWED_LIGHTING = {
    "daylight",
    "overcast",
    "indoor_led",
    "indoor_fluorescent",
    "low_light_shadow",
    "mixed_glare",
}
ALLOWED_STATUSES = {"verified", "ambiguous_review", "excluded_corrupt"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_annotation_row(row: dict[str, Any]) -> None:
    """Validate a single CSV annotation row against the Step 4 schema & mixed-material policy."""
    missing = [col for col in REQUIRED_SCHEMA_COLUMNS if col not in row]
    if missing:
        raise ValueError(f"Missing required schema columns: {missing}")

    if not str(row["image_path"]).strip():
        raise ValueError("image_path must be non-empty.")

    label = str(row["binary_label"]).strip()
    if label not in ALLOWED_BINARY_LABELS:
        raise ValueError(f"Invalid binary_label '{label}'.")

    subtype = str(row["material_subtype"]).strip()
    if label == "textile" and subtype not in TEXTILE_SUBTYPES:
        raise ValueError(f"Invalid textile material_subtype '{subtype}'.")
    if label == "non_textile" and subtype not in NON_TEXTILE_SUBTYPES:
        raise ValueError(f"Invalid non_textile material_subtype '{subtype}'.")
    if label == "ambiguous_review" and subtype not in AMBIGUOUS_SUBTYPES:
        raise ValueError(f"Invalid ambiguous_review material_subtype '{subtype}'.")

    if not str(row["collection_site"]).strip():
        raise ValueError("collection_site must be non-empty.")
    if str(row["background_type"]).strip() not in ALLOWED_BACKGROUNDS:
        raise ValueError(f"Invalid background_type '{row['background_type']}'.")
    if str(row["lighting"]).strip() not in ALLOWED_LIGHTING:
        raise ValueError(f"Invalid lighting '{row['lighting']}'.")

    is_mixed_raw = str(row["is_mixed"]).strip().lower()
    if is_mixed_raw not in {"true", "false"}:
        raise ValueError(f"Invalid boolean is_mixed '{row['is_mixed']}'.")
    is_mixed = is_mixed_raw == "true"

    status = str(row["annotation_status"]).strip()
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid annotation_status '{status}'.")
    if label == "ambiguous_review" and status == "verified":
        raise ValueError("ambiguous_review rows cannot be marked 'verified' for supervised training.")

    annotator = str(row["annotator_id"]).strip()
    if not annotator:
        raise ValueError("annotator_id must be non-empty.")
    # Policy: mixed composites approved as `verified` require explicit dual-annotator ID (`dual`)
    if is_mixed and status == "verified" and "dual" not in annotator.lower():
        raise ValueError(
            "Verified mixed-material rows must record dual-annotator consensus in annotator_id."
        )


def validate_split_leakage(
    records: list[dict[str, str]],
    realwaste_excluded_paths: set[str] | None = None,
) -> None:
    """Enforce site-level external test isolation, session grouping, and RealWaste exclusion."""
    sites_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "external_test": set()}
    groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "external_test": set()}
    seen_paths: set[str] = set()
    norm_excluded = (
        {os.path.normcase(p.strip()) for p in realwaste_excluded_paths}
        if realwaste_excluded_paths
        else set()
    )

    for rec in records:
        split = rec["split"]
        if split not in sites_by_split:
            raise ValueError(f"Unsupported split '{split}'.")
        norm_path = os.path.normcase(rec["image_path"].strip())
        if norm_path in seen_paths:
            raise ValueError(f"Duplicate image_path across records: {rec['image_path']}")
        seen_paths.add(norm_path)
        if norm_path in norm_excluded:
            raise ValueError(f"RealWaste contamination detected in external dataset: {rec['image_path']}")

        sites_by_split[split].add(rec["collection_site"])
        groups_by_split[split].add(f"{rec['collection_site']}::{rec['session_group']}")

    dev_sites = sites_by_split["train"] | sites_by_split["validation"]
    overlap_sites = dev_sites & sites_by_split["external_test"]
    if overlap_sites:
        raise ValueError(f"External test site leakage detected: {sorted(overlap_sites)}")

    overlap_groups = groups_by_split["train"] & groups_by_split["validation"]
    if overlap_groups:
        raise ValueError(f"Train/validation session group leakage detected: {sorted(overlap_groups)}")


def test_schema_csv_header_exact_and_no_invented_rows() -> None:
    assert SCHEMA_CSV_PATH.exists(), f"Missing schema file: {SCHEMA_CSV_PATH}"
    with SCHEMA_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == REQUIRED_SCHEMA_COLUMNS
        rows = list(reader)
    assert len(rows) == 0, "Schema CSV must not contain invented images or fabricated labels."


def test_experiment_plan_contains_all_required_design_sections() -> None:
    assert EXPERIMENT_PLAN_PATH.exists(), f"Missing plan file: {EXPERIMENT_PLAN_PATH}"
    text = EXPERIMENT_PLAN_PATH.read_text(encoding="utf-8")

    required_terms = [
        "cotton_garment",
        "synthetic_garment",
        "towel_rag",
        "nonwoven_mask_wipe",
        "woven_pp_sack",
        "tarpaulin",
        "fabric_glove",
        "mixed_soiled_textile",
        "crumpled_wet_paper",
        "plastic_bag_film",
        "metal_foil",
        "cardboard",
        "ambiguous_review",
        "is_mixed",
        "ood_evaluation_manifest.csv",
        "Logistic Regression",
        "Linear Classifier",
        "Small Binary MLP",
        "AUROC",
        "AUPR",
        "False-Negative Rate",
        "False-Positive Rate",
        "Per-site",
        "known_material",
        "possible_textile_or_ood",
        "uncertain_or_mixed",
        "CPU",
    ]
    for term in required_terms:
        assert term.lower() in text.lower(), f"Missing required concept '{term}' in experiment plan."


def test_annotation_row_and_mixed_policy_validation() -> None:
    valid_textile = {
        "image_path": "site_a/tex_001.jpg",
        "binary_label": "textile",
        "material_subtype": "cotton_garment",
        "collection_site": "site_a",
        "background_type": "conveyor_belt",
        "lighting": "indoor_led",
        "is_mixed": "false",
        "annotation_status": "verified",
        "annotator_id": "ann_01",
    }
    validate_annotation_row(valid_textile)

    valid_mixed_dual = {
        "image_path": "site_a/mix_001.jpg",
        "binary_label": "textile",
        "material_subtype": "mixed_soiled_textile",
        "collection_site": "site_a",
        "background_type": "sorting_bin",
        "lighting": "daylight",
        "is_mixed": "true",
        "annotation_status": "verified",
        "annotator_id": "ann_dual_01_02",
    }
    validate_annotation_row(valid_mixed_dual)

    ambiguous_composite = {
        "image_path": "site_a/boot_001.jpg",
        "binary_label": "ambiguous_review",
        "material_subtype": "composite_ambiguous",
        "collection_site": "site_a",
        "background_type": "concrete",
        "lighting": "overcast",
        "is_mixed": "true",
        "annotation_status": "ambiguous_review",
        "annotator_id": "ann_01",
    }
    validate_annotation_row(ambiguous_composite)

    # Single-annotator auto-approval of mixed item must fail
    bad_mixed = dict(valid_mixed_dual, annotator_id="ann_01")
    with pytest.raises(ValueError, match="dual-annotator"):
        validate_annotation_row(bad_mixed)

    # Mismatched subtype must fail
    bad_subtype = dict(valid_textile, binary_label="non_textile")
    with pytest.raises(ValueError, match="Invalid non_textile"):
        validate_annotation_row(bad_subtype)


def test_leakage_guards_block_site_session_and_realwaste_overlap() -> None:
    clean_records = [
        {"image_path": "ext/s1/a.jpg", "split": "train", "collection_site": "site_1", "session_group": "sess_a"},
        {"image_path": "ext/s2/b.jpg", "split": "validation", "collection_site": "site_2", "session_group": "sess_b"},
        {"image_path": "ext/s3/c.jpg", "split": "external_test", "collection_site": "site_3", "session_group": "sess_c"},
    ]
    validate_split_leakage(clean_records, realwaste_excluded_paths={"realwaste/tex.jpg"})

    # Same site leaking into external_test
    site_leak = clean_records + [
        {"image_path": "ext/s1/d.jpg", "split": "external_test", "collection_site": "site_1", "session_group": "sess_z"}
    ]
    with pytest.raises(ValueError, match="External test site leakage"):
        validate_split_leakage(site_leak)

    # Same session group split across train and validation
    sess_leak = clean_records + [
        {"image_path": "ext/s1/e.jpg", "split": "validation", "collection_site": "site_1", "session_group": "sess_a"}
    ]
    with pytest.raises(ValueError, match="session group leakage"):
        validate_split_leakage(sess_leak)

    # RealWaste contamination rejected
    rw_leak = clean_records + [
        {"image_path": "realwaste/tex.jpg", "split": "external_test", "collection_site": "site_4", "session_group": "sess_d"}
    ]
    with pytest.raises(ValueError, match="RealWaste contamination"):
        validate_split_leakage(rw_leak, realwaste_excluded_paths={"realwaste/tex.jpg"})


def test_production_checkpoint_and_thresholds_remain_unmodified() -> None:
    if SANITIZED_LOCKED_THRESHOLDS_PATH.exists():
        sanitized_payload = json.loads(SANITIZED_LOCKED_THRESHOLDS_PATH.read_text(encoding="utf-8"))
        assert sanitized_payload["checkpoint"]["sha256"] == EXPECTED_FIVE_CLASS_CKPT_SHA256
    if FIVE_CLASS_CKPT_PATH.exists():
        assert _sha256(FIVE_CLASS_CKPT_PATH) == EXPECTED_FIVE_CLASS_CKPT_SHA256
    if LOCKED_THRESHOLDS_PATH.exists():
        assert _sha256(LOCKED_THRESHOLDS_PATH) == (
            "c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7"
        )
