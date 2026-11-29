"""Lightweight five-class classification head for SmartWaste AI Phase 4."""

from __future__ import annotations

import torch
import torch.nn as nn

EXPECTED_INPUT_DIM = 768
DEFAULT_HIDDEN_DIM = 128
DEFAULT_DROPOUT = 0.25
DEFAULT_INIT_SEED = 42

# Exact five-class material label mapping (0..4)
FIVE_CLASS_ID2LABEL: dict[int, str] = {
    0: "cardboard",
    1: "glass",
    2: "metal",
    3: "paper",
    4: "plastic",
}
FIVE_CLASS_LABEL2ID: dict[str, int] = {
    label: idx for idx, label in FIVE_CLASS_ID2LABEL.items()
}


class FiveClassWasteHead(nn.Module):
    """Lightweight MLP head mapping 768-D SigLIP mean-pooled features to 5 classes.

    Architecture:
        LayerNorm(768) -> Dropout(0.25) -> Linear(768, 128) -> GELU
        -> Dropout(0.25) -> Linear(128, 5)
    """

    def __init__(
        self,
        input_dim: int = EXPECTED_INPUT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_classes: int = len(FIVE_CLASS_ID2LABEL),
        dropout: float = DEFAULT_DROPOUT,
        seed: int | None = DEFAULT_INIT_SEED,
    ) -> None:
        super().__init__()
        if input_dim != EXPECTED_INPUT_DIM:
            raise ValueError(
                f"Expected input_dim={EXPECTED_INPUT_DIM} to match SigLIP vision backbone, got {input_dim}."
            )
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if num_classes != len(FIVE_CLASS_ID2LABEL):
            raise ValueError(
                f"num_classes must equal {len(FIVE_CLASS_ID2LABEL)}, got {num_classes}."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout
        self.id2label = dict(FIVE_CLASS_ID2LABEL)
        self.label2id = dict(FIVE_CLASS_LABEL2ID)

        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int | None = DEFAULT_INIT_SEED) -> None:
        """Initialize layers deterministically when `seed` is provided."""
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))

        for module in self.network:
            if isinstance(module, nn.Linear):
                bound = (6.0 / (module.in_features + module.out_features)) ** 0.5
                with torch.no_grad():
                    module.weight.uniform_(-bound, bound, generator=generator)
                    if module.bias is not None:
                        module.bias.zero_()
            elif isinstance(module, nn.LayerNorm):
                with torch.no_grad():
                    module.weight.fill_(1.0)
                    module.bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Validate 2D 768-D floating features and return 5-class logits."""
        if not isinstance(features, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor input, got {type(features).__name__}.")
        if not torch.is_floating_point(features):
            raise ValueError(f"Expected floating-point features tensor, got dtype {features.dtype}.")
        if features.ndim != 2:
            raise ValueError(
                f"Expected 2D features tensor of shape (batch_size, {self.input_dim}), "
                f"got {tuple(features.shape)}."
            )
        if features.shape[0] <= 0:
            raise ValueError("Input batch size must be positive.")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, got {features.shape[1]}."
            )

        logits = self.network(features)
        if logits.ndim != 2 or logits.shape != (features.shape[0], self.num_classes):
            raise RuntimeError(
                f"Unexpected head output shape {tuple(logits.shape)}; "
                f"expected {(features.shape[0], self.num_classes)}."
            )
        return logits
