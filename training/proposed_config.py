"""Proposed standalone configuration for Phase 4 Strategy A CPU training.

NOTE: This file is a planning/specification artifact only. It is NOT connected
to `model.py`, `config.py`, `utils/preprocessing.py`, or `utils/prediction.py`,
and no training has been executed.
"""

PROPOSED_BACKBONE_MODEL_ID = "introvoyz045/Trash-Net"

# Standalone 5-class material label mapping (excludes 'trash' and OOD categories)
PROPOSED_FIVE_CLASS_ID2LABEL = {
    0: "cardboard",
    1: "glass",
    2: "metal",
    3: "paper",
    4: "plastic",
}
PROPOSED_FIVE_CLASS_LABEL2ID = {
    label: idx for idx, label in PROPOSED_FIVE_CLASS_ID2LABEL.items()
}

# Input & feature extraction specification (verified from SiglipForImageClassification)
FEATURE_EXTRACTION_CONFIG = {
    "embedding_source": "torch.mean(vision_model(pixel_values).last_hidden_state, dim=1)",
    "embedding_dim": 768,
    "freeze_vision_model": True,
    "batch_size": 16,
    "num_workers": 0,
    "train_manifest": "evaluation/results/train_manifest.csv",
    "validation_manifest": "evaluation/results/validation_manifest.csv",
    "held_out_test_csv": "evaluation/results/five_class_predictions.csv",
}

# Lightweight trainable 5-class head & CPU training hyperparameters
PROPOSED_HEAD_TRAINING_CONFIG = {
    "strategy": "frozen_backbone_mlp_head",
    "hidden_dim": 128,
    "dropout": 0.25,
    "use_layer_norm": True,
    "num_classes": 5,
    "batch_size": 64,
    "max_epochs": 50,
    "optimizer": "AdamW",
    "learning_rate": 5e-4,
    "weight_decay": 1e-2,
    "scheduler": "CosineAnnealingLR",
    "eta_min": 1e-6,
    "label_smoothing": 0.05,
    "use_inverse_freq_class_weights": True,
    "selection_metric": "val_macro_f1",
    "early_stopping_patience": 8,
    "early_stopping_min_delta": 1e-4,
    "random_state": 42,
}
