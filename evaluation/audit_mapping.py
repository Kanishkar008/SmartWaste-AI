"""Phase 3, Step 2: Dataset Label Mapping Audit for UCI RealWaste.

Generates unbiased visual contact sheets (without model predictions) and a blank
manual annotation template for all 100 audited `Miscellaneous Trash` images, plus
a representative contact sheet for the other five closed-set categories and a
structured audit report (`evaluation/results/label_mapping_audit.txt`).

Does not modify Phase 1 modules, `predictions.csv`, or existing Phase 2/3 results.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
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
DEFAULT_FIVE_CLASS_SAMPLE_PER_CLASS = 10

MISC_AUDIT_CSV_COLUMNS = [
    "image_path",
    "original_dataset_label",
    "manually_identified_material",
    "mapping_confidence",
    "notes",
]

ALLOWED_AUDIT_CATEGORIES = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "mixed_or_composite",
    "other_or_unclear",
)

FIVE_MATERIAL_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic")

REALWASTE_FOLDER_NAMES = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Miscellaneous Trash",
}

# Verified findings from inspecting local RealWaste README.md and both audit contact sheets:
# `miscellaneous_trash_audit_gallery.png` (n=100) and `five_categories_audit_gallery.png` (n=50).
REALWASTE_AUDIT_VISUAL_FINDINGS: dict[str, list[str]] = {
    "category_overlap": [
        "[Visual Observation] `Cardboard` vs. `Paper`: `Cardboard` includes glossy printed retail cartons (`Cardboard_201.jpg`, `Cardboard_211.jpg`, `Cardboard_227.jpg`) and coated liquid cartons (`Cardboard_82.jpg`) alongside molded pulp (`Cardboard_145.jpg`, `Cardboard_163.jpg`), overlapping visually with printed/thick `Paper` items (`Paper_167.jpg`, `Paper_353.jpg`).",
        "[Visual Observation] `Glass` vs. `Plastic`: Transparent clamshells and water bottles in `Plastic` (`Plastic_451.jpg`, `Plastic_454.jpg`, `Plastic_811.jpg`, `Plastic_907.jpg`) share translucency/specular highlights with intact and shattered `Glass` (`Glass_107.jpg`, `Glass_214.jpg`, `Glass_348.jpg`), while top-down capped glass jars (`Glass_389.jpg`) hide glass bodies.",
        "[Visual Observation] `Miscellaneous Trash` vs. closed-set material classes: Several images inside `Miscellaneous Trash` visibly contain paper/cardboard books and notebooks (`#54`: `_343.jpg`, `#55`: `_348.jpg`, `#56`: `_349.jpg`, `#57`: `_352.jpg`, `#58`: `_355.jpg`), metal hardware (`#17`: `_171.jpg`, `#43`: `_294.jpg`), or rigid plastic parts (`#3`: `_117.jpg`, `#90`: `_53.jpg`).",
    ],
    "misc_homogeneity": [
        "[Visual Observation] No. Inspecting all 100 images in `miscellaneous_trash_audit_gallery.png` confirms `Miscellaneous Trash` is highly heterogeneous rather than a single material class.",
        "[Visual Observation] Observed object groups include: (a) sponges, foam blocks, and cleaning cloths/wipes (`#10`-`#14`, `#21`, `#29`, `#33`, `#44`, `#63`, `#65`, `#81`, `#85`-`#88`, `#95`); (b) hardcover/spiral books and notebooks (`#54`-`#58`); (c) broken ceramic/pottery dishware (`#25`-`#27`, `#34`, `#35`); (d) electronics, wires, outlets, circuit boards, and light bulbs (`#7`, `#39`, `#40`, `#47`, `#48`, `#68`, `#76`, `#77`); (e) hair/dust/lint clumps (`#30`, `#31`, `#37`, `#46`, `#50`, `#62`); (f) backpacks, pouches, straps, toothbrushes, pens, syringes, rubber/automotive parts, and vacuum attachments (`#1`, `#5`, `#6`, `#8`, `#18`, `#19`, `#28`, `#36`, `#70`, `#72`, `#73`, `#75`, `#94`, `#97`-`#99`); and (g) metal screws/brackets and wood/board scraps (`#17`, `#43`, `#52`, `#100`).",
        "[Visual Observation] Consequently, not every `Miscellaneous Trash` image is out-of-distribution for the five material classes, nor do the remaining items form a single visually coherent `trash` material.",
    ],
    "misc_mapping_validity": [
        "[Fact] Under Phase 2 closed-set evaluation, `Miscellaneous Trash -> trash` achieved 5.00% recall (5/100) and accounted for 95 of the 324 closed-set errors.",
        "[Fact] RealWaste documentation describes `Miscellaneous Trash` as a residual catch-all for heterogeneous landfill items that do not fit the other eight RealWaste classes.",
        "[Visual Observation] Many audited images are multi-material composites (backpacks, electronics, toothbrushes, mop heads), non-recyclable household materials absent from the 5 material classes (ceramics, sponges, hair/lint, rubber), or recognizable paper/metal items (books, screws, brackets).",
        "[Hypothesis] Mapping RealWaste `Miscellaneous Trash` directly to Trash-Net `trash` is semantically invalid as a homogeneous ground-truth class, causing material-recognizable items (such as books -> `paper` or brackets -> `metal`/`cardboard`) and residual composites to be scored as errors under a single label.",
    ],
    "five_categories_defensibility": [
        "[Visual Observation] `Cardboard -> cardboard`: Mostly defensible. Corrugated cardboard and molded pulp trays clearly belong to cardboard/fiberboard, though glossy printed cartons (`Cardboard_201.jpg`, `Cardboard_211.jpg`, `Cardboard_227.jpg`) and coated liquid cartons (`Cardboard_82.jpg`) create boundary ambiguity with `paper`.",
        "[Visual Observation] `Glass -> glass`: Defensible. All 10 sampled images are glass bottles, jars, or shattered glass shards (`Glass_107.jpg`, `Glass_214.jpg`, `Glass_220.jpg`, `Glass_324.jpg`), with ambiguity arising from broken shards on concrete and top-down capped views (`Glass_389.jpg`).",
        "[Visual Observation] `Metal -> metal`: Strongly defensible. All 10 sampled items are clearly metal (tin/aluminum cans, aerosol can, foil dishes/sheets, mint tin, hardware bolt), despite crushing, food residue (`Metal_489.jpg`), or printed labels (`Metal_297.jpg`).",
        "[Visual Observation] `Paper -> paper`: Defensible. All 10 sampled items are paper products (flyers, receipts, kraft paper bag, envelopes, newspaper, bound printed sheets), with minor visual overlap with thin/printed `Cardboard` and paper books found inside `Miscellaneous Trash`.",
        "[Visual Observation] `Plastic -> plastic`: Defensible. All 10 sampled items are rigid or flexible plastics (PET bottles, clamshells, food tubs, trays, plant pots), with visual overlap with `Glass` on clear containers and opacity ambiguity on dark/terracotta pots (`Plastic_205.jpg`, `Plastic_241.jpg`).",
    ],
    "recommendation": [
        "[Primary Recommendation — Option B (Exclude from closed-set accuracy and analyze separately)]: Recommend Option B for evaluating the unmodified 6-class Trash-Net model on RealWaste. `Miscellaneous Trash` is documented and visually confirmed as a heterogeneous residual landfill category rather than a coherent material class; keeping it in the 6-class accuracy denominator conflates taxonomy mismatch with model material-classification performance. Reporting it separately alongside the 3 unsupported categories (`Food Organics`, `Textile Trash`, `Vegetation`) preserves original dataset labels without altering ground truth.",
        "[Secondary Option — Option C (Manual re-annotation via `miscellaneous_trash_manual_audit.csv`)]: If retaining recoverable single-material items from `Miscellaneous Trash` is desired for a secondary diagnostic slice, manually annotate the blank `miscellaneous_trash_manual_audit.csv` template using the 7 audit categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `mixed_or_composite`, `other_or_unclear`). Items marked `mixed_or_composite` or `other_or_unclear` (sponges, ceramics, e-waste, hair/lint, backpacks) must still remain excluded from pure material closed-set accuracy.",
        "[Not Recommended — Option A (Remain mapped to Trash)]: Retaining `Miscellaneous Trash -> trash` as a headline closed-set class distorts overall accuracy and penalizes the model when it identifies paper books or metal hardware inside that folder.",
        "Per Phase 3 Step 2 scope, neither Option B nor Option C has been implemented automatically.",
    ],
}


def load_evaluated_rows(predictions_csv: Path) -> list[dict[str, str]]:
    """Read `predictions.csv` rows without modifying the file."""
    if not predictions_csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_csv}")
    with predictions_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Predictions CSV is empty: {predictions_csv}")
    return rows


def extract_miscellaneous_trash_rows(prediction_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return the audited `Miscellaneous Trash` rows sorted deterministically by filename."""
    misc_rows = [
        row
        for row in prediction_rows
        if row["true_label"].strip().lower() == "trash"
        or "miscellaneous trash" in row["image_path"].lower()
    ]
    return sorted(misc_rows, key=lambda r: Path(r["image_path"]).name)


def select_five_category_samples(
    prediction_rows: list[dict[str, str]],
    samples_per_class: int = DEFAULT_FIVE_CLASS_SAMPLE_PER_CLASS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, list[dict[str, str]]]:
    """Reproducibly select `samples_per_class` rows from each of the 5 non-trash classes."""
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")

    rng = random.Random(random_state)
    selected: dict[str, list[dict[str, str]]] = {}

    for cls in FIVE_MATERIAL_CLASSES:
        cls_rows = sorted(
            (r for r in prediction_rows if r["true_label"].strip().lower() == cls),
            key=lambda r: r["image_path"],
        )
        if len(cls_rows) < samples_per_class:
            raise ValueError(
                f"Class '{cls}' has only {len(cls_rows)} rows, fewer than {samples_per_class}."
            )
        selected[cls] = sorted(
            rng.sample(cls_rows, k=samples_per_class),
            key=lambda r: Path(r["image_path"]).name,
        )
    return selected


def build_manual_audit_template_rows(
    misc_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Build blank manual annotation rows for `miscellaneous_trash_manual_audit.csv`.

    Never fills `manually_identified_material`, `mapping_confidence`, or `notes`.
    """
    return [
        {
            "image_path": row["image_path"],
            "original_dataset_label": "Miscellaneous Trash",
            "manually_identified_material": "",
            "mapping_confidence": "",
            "notes": "",
        }
        for row in misc_rows
    ]


def write_manual_audit_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    """Write the manual audit CSV template with exact schema and blank annotation fields."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MISC_AUDIT_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in MISC_AUDIT_CSV_COLUMNS})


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


def save_contact_sheet(
    items: list[tuple[str, str]],
    output_path: Path,
    dataset_dir: Path,
    title: str,
    ncols: int = 10,
    thumb_size: int = 320,
    dpi: int = 150,
) -> None:
    """Render an unbiased contact sheet (no model predictions shown).

    Args:
        items: Sequence of `(image_path, caption)` tuples.
        output_path: Destination PNG path.
        dataset_dir: Root directory containing RealWaste images.
        title: Figure title.
        ncols: Number of grid columns.
        thumb_size: Max thumbnail dimension in pixels.
        dpi: Output PNG DPI.
    """
    if not items:
        raise ValueError("Cannot generate an empty contact sheet.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_items = len(items)
    nrows = math.ceil(n_items / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(ncols * 2.5, nrows * 2.7),
        dpi=dpi,
    )
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    for idx, ax in enumerate(axes_arr.flat):
        if idx >= n_items:
            ax.axis("off")
            continue

        img_rel_path, caption = items[idx]
        resolved = _resolve_image_path(img_rel_path, dataset_dir=dataset_dir)
        with Image.open(resolved) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_img.thumbnail((thumb_size, thumb_size))
            ax.imshow(rgb_img)

        ax.set_title(caption, fontsize=7.5, pad=4, color="#111111")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.7)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def read_local_realwaste_readme(dataset_dir: Path) -> str:
    """Locate and read the local RealWaste README.md if present."""
    candidates = sorted(dataset_dir.rglob("README.md"))
    if not candidates:
        return "Local RealWaste README.md was not found under dataset directory."
    return candidates[0].read_text(encoding="utf-8").strip()


def format_audit_report(
    local_readme_text: str,
    misc_count: int,
    five_class_sample_per_class: int,
    random_state: int,
    visual_findings: dict[str, Any] | None = None,
) -> str:
    """Build `label_mapping_audit.txt` clearly separating facts, observations, and hypotheses."""
    findings = visual_findings or {}
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 3, Step 2: Dataset Label Mapping Audit Report")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Scope & Safeguards:")
    lines.append(
        "- This audit inspects RealWaste documentation, all "
        f"{misc_count} audited `Miscellaneous Trash` images, and {five_class_sample_per_class} sampled images "
        f"per class (random_state={random_state}) from the remaining five categories."
    )
    lines.append(
        "- Model predictions were NOT used as ground truth in the audit galleries, and `predictions.csv` "
        "was NOT modified."
    )
    lines.append("")

    lines.append("1. Original Dataset Category Definitions (Documented Facts)")
    lines.append("-" * 72)
    lines.append("[Fact - Local Dataset Documentation (`data/realwaste/realwaste-main/README.md`)]:")
    for line in local_readme_text.splitlines():
        lines.append(f"  > {line}")
    lines.append("")
    lines.append("[Fact - Documentation Gap in Local README.md]:")
    lines.append(
        "  - Local `README.md` documents the collection facility (Whyte's Gully Waste and Resource "
        "Recovery facility in Wollongong, NSW, Australia), the 9 category names with total image counts "
        "(4,752 total), and notes that Plastic can be subdivided into Transparent Plastic / Opaque Plastic."
    )
    lines.append(
        "  - Local `README.md` does NOT provide textual definitions for `Miscellaneous Trash` or explicit "
        "boundary rules separating the six material categories."
    )
    lines.append("[Fact - External Paper / UCI Dataset Documentation]:")
    lines.append(
        "  - The cited paper (`RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification "
        "Using Deep Learning`, MDPI Information 14(12):633) describes `Miscellaneous Trash` as a "
        "catch-all category for heterogeneous, unstandardized, or composite landfill items received at the "
        "facility that do not cleanly fit into the other eight categories."
    )
    lines.append("")

    lines.append("2. Observed Category Overlap (Visual Observations)")
    lines.append("-" * 72)
    overlap_notes = findings.get("category_overlap") or [
        "Pending manual inspection of `miscellaneous_trash_audit_gallery.png` and `five_categories_audit_gallery.png`."
    ]
    for note in overlap_notes:
        lines.append(f"  - {note}")
    lines.append("")

    lines.append("3. Is `Miscellaneous Trash` a Homogeneous Material Class?")
    lines.append("-" * 72)
    misc_notes = findings.get("misc_homogeneity") or [
        "Pending manual inspection of all 100 images in `miscellaneous_trash_audit_gallery.png`."
    ]
    for note in misc_notes:
        lines.append(f"  - {note}")
    lines.append("")

    lines.append("4. Why Mapping `Miscellaneous Trash -> trash` May Be Invalid (Facts & Hypotheses)")
    lines.append("-" * 72)
    invalid_notes = findings.get("misc_mapping_validity") or [
        "[Fact] Under Phase 2 closed-set evaluation, `Miscellaneous Trash -> trash` achieved 5.00% recall (5/100).",
        "[Hypothesis] `Miscellaneous Trash` appears to act as a semantic catch-all containing recognizable paper, cardboard, metal, plastic, and composite items rather than a uniform material class.",
    ]
    for note in invalid_notes:
        lines.append(f"  - {note}")
    lines.append("")

    lines.append("5. Defensibility Assessment of the Other Five Mappings (Visual Observations)")
    lines.append("-" * 72)
    five_notes = findings.get("five_categories_defensibility") or [
        "Pending manual inspection of `five_categories_audit_gallery.png`."
    ]
    for note in five_notes:
        lines.append(f"  - {note}")
    lines.append("")

    lines.append("6. Limitations of This Audit")
    lines.append("-" * 72)
    lines.append(
        "  - Audit galleries inspect the 100 sampled `Miscellaneous Trash` images and a 10-image-per-class "
        f"(50-image total) subsample of the other five classes rather than all 4,752 RealWaste images."
    )
    lines.append(
        "  - Local `README.md` lacks explicit labeling guidelines used by the original RealWaste annotators, "
        "so material vs. composite distinctions rely on visual appearance in RGB photographs."
    )
    lines.append(
        "  - `miscellaneous_trash_manual_audit.csv` intentionally leaves `manually_identified_material`, "
        "`mapping_confidence`, and `notes` blank for human annotation; this audit does not fabricate per-image labels."
    )
    lines.append(
        "  - Trash-Net (`introvoyz045/Trash-Net`) was trained on `garythung/trashnet`, whose `trash` class "
        "definition was not inspected at the individual training-image level in this workspace."
    )
    lines.append("")

    lines.append("7. Recommendation (Options A / B / C — Not Implemented Automatically)")
    lines.append("-" * 72)
    rec_notes = findings.get("recommendation") or [
        "Review `miscellaneous_trash_audit_gallery.png` and complete `miscellaneous_trash_manual_audit.csv` before choosing Option A, B, or C."
    ]
    for note in rec_notes:
        lines.append(f"  - {note}")
    lines.append("")
    return "\n".join(lines)


def run_label_mapping_audit(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    five_class_samples: int = DEFAULT_FIVE_CLASS_SAMPLE_PER_CLASS,
    random_state: int = DEFAULT_RANDOM_STATE,
    visual_findings: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Generate contact sheets, manual audit CSV template, and audit report."""
    results_root = Path(results_dir)
    dataset_root = Path(dataset_dir)
    predictions_csv = results_root / "predictions.csv"

    prediction_rows = load_evaluated_rows(predictions_csv)
    misc_rows = extract_miscellaneous_trash_rows(prediction_rows)
    if not misc_rows:
        raise ValueError("No Miscellaneous Trash rows found in predictions.csv.")

    five_class_rows = select_five_category_samples(
        prediction_rows,
        samples_per_class=five_class_samples,
        random_state=random_state,
    )

    # Task 2: Contact sheet of all 100 Miscellaneous Trash samples (NO model predictions shown)
    misc_gallery_path = results_root / "miscellaneous_trash_audit_gallery.png"
    misc_items = [
        (row["image_path"], f"#{idx + 1}: {Path(row['image_path']).name}")
        for idx, row in enumerate(misc_rows)
    ]
    save_contact_sheet(
        items=misc_items,
        output_path=misc_gallery_path,
        dataset_dir=dataset_root,
        title=f"Miscellaneous Trash Manual Audit Gallery (n={len(misc_items)}, No Predictions Shown)",
        ncols=10,
        thumb_size=320,
        dpi=150,
    )

    # Task 3: Blank manual annotation template CSV
    misc_audit_csv_path = results_root / "miscellaneous_trash_manual_audit.csv"
    template_rows = build_manual_audit_template_rows(misc_rows)
    write_manual_audit_csv(template_rows, misc_audit_csv_path)

    # Task 4: Representative contact sheet for the other 5 categories (NO model predictions shown)
    five_gallery_path = results_root / "five_categories_audit_gallery.png"
    five_items: list[tuple[str, str]] = []
    for cls in FIVE_MATERIAL_CLASSES:
        folder_label = REALWASTE_FOLDER_NAMES[cls]
        for row in five_class_rows[cls]:
            five_items.append(
                (row["image_path"], f"{folder_label}\n{Path(row['image_path']).name}")
            )
    save_contact_sheet(
        items=five_items,
        output_path=five_gallery_path,
        dataset_dir=dataset_root,
        title=(
            f"Representative Audit Sample: 5 RealWaste Material Classes "
            f"({five_class_samples}/class, random_state={random_state}, No Predictions Shown)"
        ),
        ncols=five_class_samples,
        thumb_size=320,
        dpi=150,
    )

    # Task 5: Label mapping audit report
    local_readme = read_local_realwaste_readme(dataset_root)
    report_path = results_root / "label_mapping_audit.txt"
    report_text = format_audit_report(
        local_readme_text=local_readme,
        misc_count=len(misc_rows),
        five_class_sample_per_class=five_class_samples,
        random_state=random_state,
        visual_findings=visual_findings,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "miscellaneous_trash_audit_gallery_png": misc_gallery_path,
        "miscellaneous_trash_manual_audit_csv": misc_audit_csv_path,
        "five_categories_audit_gallery_png": five_gallery_path,
        "label_mapping_audit_txt": report_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 Step 2 audit."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 3 Step 2): Dataset label mapping audit."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing evaluation/results/predictions.csv.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Root directory of extracted RealWaste dataset.",
    )
    parser.add_argument(
        "--five-class-samples",
        type=int,
        default=DEFAULT_FIVE_CLASS_SAMPLE_PER_CLASS,
        help="Number of representative images per non-trash class for Task 4 gallery.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for reproducible Task 4 sampling.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    visual_findings = (
        REALWASTE_AUDIT_VISUAL_FINDINGS
        if args.results_dir.resolve() == DEFAULT_RESULTS_DIR.resolve()
        else None
    )
    outputs = run_label_mapping_audit(
        results_dir=args.results_dir,
        dataset_dir=args.dataset_dir,
        five_class_samples=args.five_class_samples,
        random_state=args.random_state,
        visual_findings=visual_findings,
    )
    for key, path in outputs.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
