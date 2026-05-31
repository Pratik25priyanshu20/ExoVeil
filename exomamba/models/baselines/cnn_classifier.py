"""AstroNet-style 1D CNN classifier for transit detection.

Baseline implementation following Shallue & Vanderburg (2018).
Two-column CNN processing global view (2001 bins) and local view
(201 bins) independently, then merging for classification.

This is used as:
1. Sanity check that the data pipeline works end-to-end
2. Classification baseline for ablation (Experiment 5, A7)
3. Performance reference against world-model approach
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """1D convolution block: Conv → BatchNorm → ReLU → MaxPool."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        pool_size: int = 2,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(pool_size) if pool_size > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class AstroNetCNN(nn.Module):
    """AstroNet-style two-column 1D CNN for transit classification.

    Architecture:
    - Global column: 5 conv blocks processing 2001-bin global view
    - Local column: 3 conv blocks processing 201-bin local view
    - Merge: concatenate → FC → FC → sigmoid

    Args:
        global_bins: Length of global view input (default 2001).
        local_bins: Length of local view input (default 201).
        dropout: Dropout rate for FC layers.
    """

    def __init__(
        self,
        global_bins: int = 2001,
        local_bins: int = 201,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Global view column: 5 conv blocks
        self.global_column = nn.Sequential(
            ConvBlock(1, 16, kernel_size=5, pool_size=5),
            ConvBlock(16, 32, kernel_size=5, pool_size=5),
            ConvBlock(32, 64, kernel_size=5, pool_size=5),
            ConvBlock(64, 128, kernel_size=5, pool_size=5),
            ConvBlock(128, 256, kernel_size=5, pool_size=2),
        )

        # Local view column: 3 conv blocks
        self.local_column = nn.Sequential(
            ConvBlock(1, 16, kernel_size=5, pool_size=2),
            ConvBlock(16, 32, kernel_size=5, pool_size=2),
            ConvBlock(32, 64, kernel_size=5, pool_size=2),
        )

        # Compute output sizes
        self._global_out_size = self._get_conv_output_size(global_bins, self.global_column)
        self._local_out_size = self._get_conv_output_size(local_bins, self.local_column)
        merged_size = self._global_out_size + self._local_out_size

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(merged_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _get_conv_output_size(self, input_length: int, conv_layers: nn.Module) -> int:
        """Compute the flattened output size of conv layers."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_length)
            out = conv_layers(dummy)
            return out.numel()

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            global_view: (batch, 2001) global phase-folded view.
            local_view: (batch, 201) local phase-folded view.

        Returns:
            (batch, 1) logits (pre-sigmoid).
        """
        # Add channel dimension: (batch, length) → (batch, 1, length)
        g = global_view.unsqueeze(1)
        l = local_view.unsqueeze(1)

        # Process through columns
        g_features = self.global_column(g)
        l_features = self.local_column(l)

        # Flatten and merge
        g_flat = g_features.flatten(1)
        l_flat = l_features.flatten(1)
        merged = torch.cat([g_flat, l_flat], dim=1)

        return self.classifier(merged)

    def predict_proba(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
    ) -> torch.Tensor:
        """Get probability predictions (sigmoid applied)."""
        logits = self.forward(global_view, local_view)
        return torch.sigmoid(logits)
