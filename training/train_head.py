"""Phase 4 CPU training pipeline for the five-class waste classification head.

Trains only `FiveClassWasteHead` on cached 768-D embeddings from
`training/extract_features.py`, selecting checkpoints by validation macro F1
with early stopping and strict test-set isolation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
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
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.classifier_head import (
    EXPECTED_INPUT_DIM,
    FIVE_CLASS_ID2LABEL,
    FIVE_CLASS_LABEL2ID,
    FiveClassWasteHead,
)
from training.extract_features import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CPU_THREADS,
    DEFAULT_TEST_CSV,
    configure_cpu_threads,
    load_test_exclusion_paths,
)

DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "training" / "checkpoints"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training" / "outputs"
DEFAULT_SEED = 42
DEFAULT_MAX_EPOCHS = 50
DEFAULT_PATIENCE = 8
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 5e-4
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_LABEL_SMOOTHING = 0.05
CLASS_WEIGHT_IMBALANCE_RATIO_THRESHOLD = 1.5

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_macro_precision",
    "val_macro_recall",
    "val_macro_f1",
    "learning_rate",
    "is_best",
]


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Set reproducible seeds for Python, NumPy, and PyTorch CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cached_split(cache_path: Path, expected_split: str) -> dict[str, Any]:
    """Load and validate a cached feature bundle created by `extract_features.py`."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Feature cache not found: {cache_path}")

    bundle = torch.load(cache_path, map_location="cpu", weights_only=True)
    features = bundle["features"]
    labels = bundle["labels"]
    abs_paths = list(bundle["absolute_paths"])

    if features.ndim != 2 or features.shape[1] != EXPECTED_INPUT_DIM:
        raise ValueError(
            f"Expected features shape (N, {EXPECTED_INPUT_DIM}), got {tuple(features.shape)}."
        )
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("Labels tensor length does not match feature row count.")
    if len(abs_paths) != features.shape[0]:
        raise ValueError("Path list length does not match feature row count.")
    if not torch.isfinite(features).all():
        raise ValueError(f"Feature cache '{cache_path}' contains non-finite values.")
    if int(labels.min().item()) < 0 or int(labels.max().item()) >= len(FIVE_CLASS_ID2LABEL):
        raise ValueError("Feature cache contains out-of-range label IDs.")

    cached_split = bundle.get("split")
    if cached_split is not None and cached_split != expected_split:
        raise ValueError(f"Expected split '{expected_split}', got '{cached_split}'.")

    return bundle


def compute_class_weights_if_justified(
    train_labels: torch.Tensor,
    num_classes: int = len(FIVE_CLASS_ID2LABEL),
    ratio_threshold: float = CLASS_WEIGHT_IMBALANCE_RATIO_THRESHOLD,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute normalized inverse-frequency weights from training labels only if justified."""
    counts = Counter(int(x) for x in train_labels.tolist())
    if len(counts) < num_classes:
        raise ValueError(
            f"Training labels must cover all {num_classes} classes, found {sorted(counts.keys())}."
        )

    min_count = min(counts[c] for c in range(num_classes))
    max_count = max(counts[c] for c in range(num_classes))
    imbalance_ratio = max_count / min_count

    if imbalance_ratio < ratio_threshold:
        return None, {
            "used": False,
            "imbalance_ratio": imbalance_ratio,
            "reason": f"Class counts nearly balanced (ratio={imbalance_ratio:.2f} < {ratio_threshold:.2f}).",
            "train_counts": {FIVE_CLASS_ID2LABEL[c]: counts[c] for c in range(num_classes)},
        }

    total = sum(counts.values())
    raw_weights = [total / (num_classes * counts[c]) for c in range(num_classes)]
    mean_w = sum(raw_weights) / num_classes
    norm_weights = [w / mean_w for w in raw_weights]
    weight_tensor = torch.tensor(norm_weights, dtype=torch.float32)

    return weight_tensor, {
        "used": True,
        "imbalance_ratio": imbalance_ratio,
        "reason": f"Class imbalance ratio {imbalance_ratio:.2f} >= {ratio_threshold:.2f}; using normalized inverse-frequency training weights.",
        "train_counts": {FIVE_CLASS_ID2LABEL[c]: counts[c] for c in range(num_classes)},
        "weights": {FIVE_CLASS_ID2LABEL[c]: round(norm_weights[c], 4) for c in range(num_classes)},
    }


def evaluate_head(
    head: FiveClassWasteHead,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, float]:
    """Compute validation loss, accuracy, macro precision, macro recall, and macro F1."""
    head.eval()
    with torch.inference_mode():
        logits = head(val_features)
        val_loss = float(criterion(logits, val_labels).item())
        preds = logits.argmax(dim=-1).cpu().numpy()

    y_true = val_labels.cpu().numpy()
    acc = float(accuracy_score(y_true, preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        preds,
        labels=list(FIVE_CLASS_ID2LABEL.keys()),
        average="macro",
        zero_division=0,
    )
    return {
        "val_loss": val_loss,
        "val_accuracy": acc,
        "val_macro_precision": float(macro_p),
        "val_macro_recall": float(macro_r),
        "val_macro_f1": float(macro_f1),
    }


def save_training_curves(history_rows: list[dict[str, Any]], output_path: Path) -> None:
    """Plot train/validation loss and validation macro F1 / accuracy curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(r["epoch"]) for r in history_rows]
    train_losses = [float(r["train_loss"]) for r in history_rows]
    val_losses = [float(r["val_loss"]) for r in history_rows]
    val_f1s = [float(r["val_macro_f1"]) for r in history_rows]
    val_accs = [float(r["val_accuracy"]) for r in history_rows]

    best_epochs = [int(r["epoch"]) for r in history_rows if r["is_best"]]
    best_epoch = best_epochs[-1] if best_epochs else epochs[-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax1.plot(epochs, train_losses, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, val_losses, label="Validation Loss", marker="s", markersize=3)
    ax1.axvline(best_epoch, color="#666666", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, val_f1s, label="Validation Macro F1", marker="o", markersize=3, color="#2ca02c")
    ax2.plot(epochs, val_accs, label="Validation Accuracy", marker="^", markersize=3, color="#1f77b4")
    ax2.axvline(best_epoch, color="#666666", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Validation Macro F1 & Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("SmartWaste AI - Five-Class Classifier Head CPU Training", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_history_csv(history_rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write epoch-by-epoch training metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for row in history_rows:
            writer.writerow({col: row[col] for col in HISTORY_COLUMNS})


def compute_detailed_validation_metrics(
    head: FiveClassWasteHead,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, Any]:
    """Compute overall, per-class P/R/F1, and 5x5 confusion matrix on validation features."""
    head.eval()
    with torch.inference_mode():
        logits = head(val_features)
        val_loss = float(criterion(logits, val_labels).item())
        preds = logits.argmax(dim=-1).cpu().numpy()

    y_true = val_labels.cpu().numpy()
    label_ids = list(FIVE_CLASS_ID2LABEL.keys())
    acc = float(accuracy_score(y_true, preds))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true,
        preds,
        labels=label_ids,
        average=None,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        preds,
        labels=label_ids,
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, preds, labels=label_ids)

    per_class = {
        FIVE_CLASS_ID2LABEL[cid]: {
            "precision": float(p[idx]),
            "recall": float(r[idx]),
            "f1_score": float(f1[idx]),
            "support": int(sup[idx]),
        }
        for idx, cid in enumerate(label_ids)
    }
    return {
        "val_loss": val_loss,
        "val_accuracy": acc,
        "val_macro_precision": float(macro_p),
        "val_macro_recall": float(macro_r),
        "val_macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def format_training_report(
    train_count: int,
    val_count: int,
    trainable_params: int,
    total_head_params: int,
    class_weight_info: dict[str, Any],
    history_rows: list[dict[str, Any]],
    best_epoch: int,
    best_details: dict[str, Any],
    early_stopped: bool,
    patience: int,
    max_epochs: int,
    duration_seconds: float,
    checkpoint_path: Path,
    seed: int,
) -> str:
    """Format `training_report.txt` with per-epoch metrics, per-class validation scores, and CM."""
    lines: list[str] = []
    lines.append("SmartWaste AI - Phase 4, Step 7: Five-Class Classifier Head Training Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. Setup & Isolation Summary")
    lines.append("-" * 78)
    lines.append(f"Cached Training Samples:   {train_count}")
    lines.append(f"Cached Validation Samples: {val_count}")
    lines.append(f"Head Architecture:         FiveClassWasteHead (768 -> 128 -> 5)")
    lines.append(f"Head Parameters:           {trainable_params:,} trainable / {total_head_params:,} total")
    lines.append(f"Random Seed:               {seed}")
    lines.append(f"Optimizer / Schedule:      AdamW + CosineAnnealingLR (max_epochs={max_epochs}, patience={patience})")
    lines.append(f"Class Weighting:           used={class_weight_info['used']} ({class_weight_info['reason']})")
    if class_weight_info.get("weights"):
        lines.append(f"Normalized Train Weights:  {class_weight_info['weights']}")
    lines.append("")

    lines.append("2. Per-Epoch Training & Validation Metrics")
    lines.append("-" * 78)
    lines.append(
        "Epoch | TrainLoss |  ValLoss |  ValAcc | MacroP | MacroR | MacroF1 | Best"
    )
    for row in history_rows:
        mark = "  *" if row["is_best"] else ""
        lines.append(
            f"{int(row['epoch']):>5} | "
            f"{float(row['train_loss']):>9.4f} | "
            f"{float(row['val_loss']):>8.4f} | "
            f"{float(row['val_accuracy']):>7.4f} | "
            f"{float(row['val_macro_precision']):>6.4f} | "
            f"{float(row['val_macro_recall']):>6.4f} | "
            f"{float(row['val_macro_f1']):>7.4f} |{mark}"
        )
    lines.append("")

    lines.append("3. Best Checkpoint Summary (Selected by Validation Macro F1)")
    lines.append("-" * 78)
    lines.append(f"Best Checkpoint:           {checkpoint_path}")
    lines.append(f"Best Epoch:                {best_epoch} / {len(history_rows)} executed")
    lines.append(f"Early Stopped:             {early_stopped} (patience={patience})")
    lines.append(f"Total Training Duration:   {duration_seconds:.3f} s")
    lines.append(f"Best Validation Macro F1:  {best_details['val_macro_f1']:.4f}")
    lines.append(f"Best Validation Accuracy:  {best_details['val_accuracy']:.4f} ({best_details['val_accuracy'] * 100:.2f}%)")
    lines.append(f"Best Validation Macro P/R: P={best_details['val_macro_precision']:.4f}, R={best_details['val_macro_recall']:.4f}")
    lines.append("")

    lines.append("4. Best Checkpoint Per-Class Validation Metrics")
    lines.append("-" * 78)
    for label in FIVE_CLASS_ID2LABEL.values():
        m = best_details["per_class"][label]
        lines.append(
            f"  - {label:<10}: Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
            f"F1={m['f1_score']:.4f}, Support={m['support']}"
        )
    lines.append("")

    lines.append("5. Best Checkpoint Validation Confusion Matrix (rows=true, cols=predicted)")
    lines.append("-" * 78)
    labels = list(FIVE_CLASS_ID2LABEL.values())
    col_w = 11
    lines.append(" " * 12 + "".join(lbl.rjust(col_w) for lbl in labels))
    cm = best_details["confusion_matrix"]
    for idx, lbl in enumerate(labels):
        lines.append(lbl.ljust(12) + "".join(str(int(v)).rjust(col_w) for v in cm[idx]))
    lines.append("")
    lines.append(
        "Note: Validation metrics evaluate only the 518-image validation split and do not imply "
        "production readiness. Held-out test images were NOT accessed."
    )
    lines.append("")
    return "\n".join(lines)


def load_trained_head_checkpoint(checkpoint_path: Path) -> tuple[FiveClassWasteHead, dict[str, Any]]:
    """Load a saved five-class head checkpoint and verify class mapping."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt["head_config"]
    head = FiveClassWasteHead(
        input_dim=int(cfg["input_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=int(cfg["num_classes"]),
        dropout=float(cfg["dropout"]),
        seed=None,
    )
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    return head, ckpt


def train_classifier_head(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_csv_path: Path | None = DEFAULT_TEST_CSV,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    dropout: float = 0.25,
    hidden_dim: int = 128,
    seed: int = DEFAULT_SEED,
    num_threads: int = DEFAULT_CPU_THREADS,
) -> dict[str, Any]:
    """Train the 5-class head on cached features with macro-F1 checkpointing and early stopping."""
    if max_epochs <= 0:
        raise ValueError(f"max_epochs must be positive, got {max_epochs}.")
    if patience <= 0:
        raise ValueError(f"patience must be positive, got {patience}.")

    configure_cpu_threads(num_threads)
    seed_everything(seed)

    cache_root = Path(cache_dir)
    train_bundle = load_cached_split(cache_root / "train_features.pt", expected_split="train")
    val_bundle = load_cached_split(cache_root / "validation_features.pt", expected_split="validation")

    train_abs = set(train_bundle["absolute_paths"])
    val_abs = set(val_bundle["absolute_paths"])
    if train_abs & val_abs:
        raise ValueError("Cache leakage detected: overlapping paths between train and validation caches.")

    if test_csv_path is not None:
        test_paths = load_test_exclusion_paths(Path(test_csv_path))
        if (train_abs & test_paths) or (val_abs & test_paths):
            raise ValueError("Held-out test leakage detected in feature caches!")

    train_features = train_bundle["features"].to(torch.float32)
    train_labels = train_bundle["labels"].to(torch.long)
    val_features = val_bundle["features"].to(torch.float32)
    val_labels = val_bundle["labels"].to(torch.long)

    class_weights, class_weight_info = compute_class_weights_if_justified(train_labels)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    eval_criterion = nn.CrossEntropyLoss(weight=class_weights)

    head = FiveClassWasteHead(
        input_dim=EXPECTED_INPUT_DIM,
        hidden_dim=hidden_dim,
        num_classes=len(FIVE_CLASS_ID2LABEL),
        dropout=dropout,
        seed=seed,
    )
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs,
        eta_min=1e-6,
    )

    loader_gen = torch.Generator(device="cpu")
    loader_gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
        num_workers=0,
    )

    checkpoint_root = Path(checkpoint_dir)
    output_root = Path(output_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = checkpoint_root / "best_five_class_head.pt"
    class_mapping_path = checkpoint_root / "class_mapping.json"
    history_csv_path = output_root / "training_history.csv"
    curves_png_path = output_root / "training_curves.png"
    report_txt_path = output_root / "training_report.txt"

    trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    total_head_params = sum(p.numel() for p in head.parameters())

    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    history_rows: list[dict[str, Any]] = []

    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        head.train()
        running_loss = 0.0
        total_seen = 0

        for batch_feats, batch_lbls in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_feats)
            loss = criterion(logits, batch_lbls)
            loss.backward()
            optimizer.step()

            bs = batch_feats.shape[0]
            running_loss += float(loss.item()) * bs
            total_seen += bs

        train_loss = running_loss / total_seen
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        val_metrics = evaluate_head(head, val_features, val_labels, eval_criterion)
        val_f1 = val_metrics["val_macro_f1"]
        is_best = val_f1 > (best_val_macro_f1 + min_delta)

        if is_best:
            best_val_macro_f1 = val_f1
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            epochs_without_improvement = 0

            ckpt_payload = {
                "head_state_dict": head.state_dict(),
                "head_config": {
                    "input_dim": EXPECTED_INPUT_DIM,
                    "hidden_dim": hidden_dim,
                    "num_classes": len(FIVE_CLASS_ID2LABEL),
                    "dropout": dropout,
                },
                "id2label": dict(FIVE_CLASS_ID2LABEL),
                "label2id": dict(FIVE_CLASS_LABEL2ID),
                "backbone_model_id": train_bundle.get("model_id", "introvoyz045/Trash-Net"),
                "pooling": "mean_last_hidden_state",
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_metrics": best_metrics,
                "class_weight_info": class_weight_info,
                "training_config": {
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "label_smoothing": label_smoothing,
                    "batch_size": batch_size,
                    "max_epochs": max_epochs,
                    "patience": patience,
                    "seed": seed,
                },
            }
            torch.save(ckpt_payload, best_checkpoint_path)
        else:
            epochs_without_improvement += 1

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["val_loss"],
                "val_accuracy": val_metrics["val_accuracy"],
                "val_macro_precision": val_metrics["val_macro_precision"],
                "val_macro_recall": val_metrics["val_macro_recall"],
                "val_macro_f1": val_f1,
                "learning_rate": current_lr,
                "is_best": is_best,
            }
        )

        if epochs_without_improvement >= patience:
            break

    duration_seconds = time.perf_counter() - t_start
    early_stopped = epochs_without_improvement >= patience

    # Reload best checkpoint from disk to verify integrity and compute detailed validation stats
    reloaded_head, _ = load_trained_head_checkpoint(best_checkpoint_path)
    best_details = compute_detailed_validation_metrics(
        reloaded_head, val_features, val_labels, eval_criterion
    )

    class_mapping_payload = {
        "id2label": {str(k): v for k, v in FIVE_CLASS_ID2LABEL.items()},
        "label2id": dict(FIVE_CLASS_LABEL2ID),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
    }
    class_mapping_path.write_text(json.dumps(class_mapping_payload, indent=2), encoding="utf-8")

    write_history_csv(history_rows, history_csv_path)
    save_training_curves(history_rows, curves_png_path)
    report_text = format_training_report(
        train_count=int(train_features.shape[0]),
        val_count=int(val_features.shape[0]),
        trainable_params=trainable_params,
        total_head_params=total_head_params,
        class_weight_info=class_weight_info,
        history_rows=history_rows,
        best_epoch=best_epoch,
        best_details=best_details,
        early_stopped=early_stopped,
        patience=patience,
        max_epochs=max_epochs,
        duration_seconds=duration_seconds,
        checkpoint_path=best_checkpoint_path,
        seed=seed,
    )
    report_txt_path.write_text(report_text, encoding="utf-8")

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_metrics": best_metrics,
        "best_val_per_class": best_details["per_class"],
        "best_val_confusion_matrix": best_details["confusion_matrix"],
        "epochs_completed": len(history_rows),
        "early_stopped": early_stopped,
        "duration_seconds": duration_seconds,
        "trainable_parameter_count": trainable_params,
        "class_weight_info": class_weight_info,
        "artifacts": {
            "best_checkpoint": best_checkpoint_path,
            "class_mapping_json": class_mapping_path,
            "training_history_csv": history_csv_path,
            "training_curves_png": curves_png_path,
            "training_report_txt": report_txt_path,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for head training."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 4): Train 5-class head on cached SigLIP features."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_CPU_THREADS)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    summary = train_classifier_head(
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        test_csv_path=args.test_csv,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_threads=args.num_threads,
    )
    print(f"Best epoch: {summary['best_epoch']} / {summary['epochs_completed']}")
    print(f"Best validation macro F1: {summary['best_val_macro_f1']:.4f}")
    print(f"Class weights used: {summary['class_weight_info']['used']} ({summary['class_weight_info']['reason']})")
    for name, path in summary["artifacts"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
