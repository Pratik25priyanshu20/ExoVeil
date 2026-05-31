"""ExoMamba World Model: learns stellar photometric behavior and predicts next flux.

The world model is the core of ExoMamba. It learns to predict what a star's
brightness should be at the next timestep. Transits are detected as systematic
deviations between predicted and actual flux.

Architecture:
    Input Embedding → Detrending Module → Transformer Encoder → Dual Output Head

Start with Transformer backbone (Phase 2). Mamba backbone added in Phase 2b.
Hybrid Mamba-Transformer assembled after both are validated.
"""

import math

import torch
import torch.nn as nn


class ContinuousTimeEncoding(nn.Module):
    """Encode irregular timestamps into positional features.

    Unlike standard sinusoidal positional encoding (which assumes uniform spacing),
    this encodes the actual time values, handling gaps and irregular cadence
    naturally. Critical for astronomical light curves with data gaps.
    """

    def __init__(self, d_model: int, max_timescales: int = 16):
        super().__init__()
        self.d_model = d_model
        # Learnable frequency and phase for each dimension
        self.freq = nn.Parameter(torch.randn(max_timescales) * 0.01)
        self.phase = nn.Parameter(torch.zeros(max_timescales))
        self.proj = nn.Linear(max_timescales * 2, d_model)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: (batch, seq_len) timestamps in days.

        Returns:
            (batch, seq_len, d_model) positional encoding.
        """
        # time: (B, T) → (B, T, 1)
        t = time.unsqueeze(-1)
        # Compute sin/cos features at multiple learned frequencies
        angles = t * self.freq.unsqueeze(0).unsqueeze(0) + self.phase.unsqueeze(0).unsqueeze(0)
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(features)


class DetrendingModule(nn.Module):
    """Learned detrending: removes low-frequency stellar variability.

    Stellar variability (rotation, spots) creates flux variations 10-1000x
    larger than transit signals. This module learns to predict and subtract
    the slow trend, leaving only short-timescale features (transits, noise).

    Inspired by Mamba-TSAD's detrending approach.
    """

    def __init__(self, d_model: int, downsample: int = 16):
        super().__init__()
        self.downsample = downsample
        # Coarse-resolution trend predictor
        self.trend_net = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=downsample, stride=downsample, padding=0),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.upsample = nn.Upsample(scale_factor=downsample, mode="linear", align_corners=False)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            Detrended features: (batch, seq_len, d_model)
        """
        B, T, D = x.shape

        # Pad to be divisible by downsample factor
        pad_len = (self.downsample - T % self.downsample) % self.downsample
        if pad_len > 0:
            x_padded = torch.nn.functional.pad(x, (0, 0, 0, pad_len))
        else:
            x_padded = x

        # Compute trend at coarse resolution
        # (B, T_pad, D) → (B, D, T_pad) for Conv1d
        x_conv = x_padded.transpose(1, 2)
        trend_coarse = self.trend_net(x_conv)
        trend = self.upsample(trend_coarse)

        # Trim to original length
        trend = trend[:, :, :T].transpose(1, 2)  # (B, T, D)

        # Gated subtraction: learn how much trend to remove
        gate_input = torch.cat([x, trend], dim=-1)
        g = self.gate(gate_input)
        detrended = x - g * trend

        return detrended


class TransformerWorldModel(nn.Module):
    """Transformer-based world model for stellar flux prediction.

    Learns to predict the next flux value given history. Uses causal
    (autoregressive) attention so each position can only attend to
    past positions.

    Architecture:
        1. Input embedding (flux → d_model)
        2. Continuous time encoding (handles irregular sampling)
        3. Detrending module (removes stellar variability)
        4. Causal Transformer encoder (captures temporal patterns)
        5. Dual output head:
           - Point prediction (predicted flux)
           - Log-variance (aleatoric uncertainty)
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 4096,
        use_detrending: bool = True,
        detrend_downsample: int = 16,
        log_var_min: float = -10.0,
        log_var_max: float = 5.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

        # Input embedding: single flux value → d_model
        self.input_proj = nn.Linear(1, d_model)

        # Continuous time encoding
        self.time_encoding = ContinuousTimeEncoding(d_model)

        # Detrending
        self.use_detrending = use_detrending
        if use_detrending:
            self.detrending = DetrendingModule(d_model, downsample=detrend_downsample)

        # Causal Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # Output heads
        self.prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.variance_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Layer norm before output
        self.output_norm = nn.LayerNorm(d_model)

        # Causal mask cache
        self._causal_mask_cache = {}

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal attention mask (upper triangular)."""
        if seq_len not in self._causal_mask_cache:
            mask = nn.Transformer.generate_square_subsequent_mask(
                seq_len, device=device
            )
            self._causal_mask_cache[seq_len] = mask
        return self._causal_mask_cache[seq_len]

    def forward(
        self,
        flux: torch.Tensor,
        time: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass: predict next flux value at each position.

        Args:
            flux: (batch, seq_len) input flux values.
            time: (batch, seq_len) timestamps in days.
            padding_mask: (batch, seq_len) True for valid, False for padding.

        Returns:
            Dictionary with:
                - pred_flux: (batch, seq_len) predicted flux
                - log_var: (batch, seq_len) log-variance (aleatoric uncertainty)
        """
        B, T = flux.shape

        # Embed flux: (B, T) → (B, T, 1) → (B, T, d_model)
        x = self.input_proj(flux.unsqueeze(-1))

        # Add time encoding
        x = x + self.time_encoding(time)

        # Detrend
        if self.use_detrending and T >= self.detrending.downsample * 2:
            x = self.detrending(x)

        # Causal mask
        causal_mask = self._get_causal_mask(T, flux.device)

        # Key padding mask for transformer (True = ignore)
        key_padding_mask = None
        if padding_mask is not None:
            key_padding_mask = ~padding_mask  # Transformer expects True = ignore

        # Transformer
        x = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )

        x = self.output_norm(x)

        # Output heads
        pred_flux = self.prediction_head(x).squeeze(-1)  # (B, T)
        log_var = self.variance_head(x).squeeze(-1)  # (B, T)

        # Clamp log variance for numerical stability
        log_var = torch.clamp(log_var, self.log_var_min, self.log_var_max)

        return {
            "pred_flux": pred_flux,
            "log_var": log_var,
        }

    def predict_with_uncertainty(
        self,
        flux: torch.Tensor,
        time: torch.Tensor,
        n_samples: int = 50,
        padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict with MC Dropout for epistemic uncertainty.

        Args:
            flux: (batch, seq_len) input flux values.
            time: (batch, seq_len) timestamps.
            n_samples: Number of MC Dropout forward passes.
            padding_mask: (batch, seq_len) padding mask.

        Returns:
            Dictionary with:
                - pred_flux: (batch, seq_len) mean prediction
                - aleatoric_var: (batch, seq_len) aleatoric variance (from output head)
                - epistemic_var: (batch, seq_len) epistemic variance (from MC Dropout)
                - total_var: (batch, seq_len) total variance (aleatoric + epistemic)
        """
        self.train()  # Enable dropout

        all_preds = []
        all_log_vars = []

        with torch.no_grad():
            for _ in range(n_samples):
                out = self.forward(flux, time, padding_mask)
                all_preds.append(out["pred_flux"])
                all_log_vars.append(out["log_var"])

        self.eval()

        preds = torch.stack(all_preds)  # (n_samples, B, T)
        log_vars = torch.stack(all_log_vars)  # (n_samples, B, T)

        # Mean prediction
        pred_mean = preds.mean(dim=0)  # (B, T)

        # Aleatoric uncertainty: mean of predicted variances
        aleatoric_var = torch.exp(log_vars).mean(dim=0)  # (B, T)

        # Epistemic uncertainty: variance of predictions
        epistemic_var = preds.var(dim=0)  # (B, T)

        # Total uncertainty
        total_var = aleatoric_var + epistemic_var

        return {
            "pred_flux": pred_mean,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
        }


class GaussianNLLLoss(nn.Module):
    """Gaussian Negative Log-Likelihood loss for heteroscedastic regression.

    L = 0.5 * [log(σ²) + (y - ŷ)² / σ²]

    The model learns both the prediction ŷ and the variance σ² (via log_var),
    so it can express "I'm uncertain about this prediction" by outputting
    high variance. This is the aleatoric uncertainty.
    """

    def __init__(self, var_regularization: float = 0.01):
        super().__init__()
        self.var_reg = var_regularization

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        log_var: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: (batch, seq_len) predicted flux.
            target: (batch, seq_len) actual flux.
            log_var: (batch, seq_len) predicted log-variance.
            mask: (batch, seq_len) True for valid positions.

        Returns:
            Scalar loss value.
        """
        var = torch.exp(log_var)
        nll = 0.5 * (log_var + (target - pred) ** 2 / var)

        # Variance regularization: discourage extreme variance values
        var_reg = self.var_reg * (log_var ** 2)
        loss = nll + var_reg

        if mask is not None:
            loss = loss * mask.float()
            return loss.sum() / mask.float().sum().clamp(min=1.0)

        return loss.mean()
