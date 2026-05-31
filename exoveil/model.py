"""TransformerWorldModel — learns stellar photometric behaviour."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousTimeEncoding(nn.Module):
    def __init__(self, d_model, n_freq=16):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_freq) * 0.01)
        self.phase = nn.Parameter(torch.zeros(n_freq))
        self.proj = nn.Linear(n_freq * 2, d_model)

    def forward(self, time):
        t = time.unsqueeze(-1)
        a = t * self.freq + self.phase
        return self.proj(torch.cat([torch.sin(a), torch.cos(a)], dim=-1))


class DetrendingModule(nn.Module):
    def __init__(self, d_model, downsample=8):
        super().__init__()
        self.downsample = downsample
        self.trend_net = nn.Sequential(
            nn.Conv1d(d_model, d_model, downsample, stride=downsample), nn.GELU(),
            nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU())
        self.upsample = nn.Upsample(scale_factor=downsample, mode='linear', align_corners=False)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

    def forward(self, x):
        B, T, D = x.shape
        pad = (self.downsample - T % self.downsample) % self.downsample
        xp = F.pad(x, (0, 0, 0, pad)) if pad > 0 else x
        trend = self.upsample(self.trend_net(xp.transpose(1, 2)))[:, :, :T].transpose(1, 2)
        return x - self.gate(torch.cat([x, trend], dim=-1)) * trend


class TransformerWorldModel(nn.Module):
    """Causal Transformer world model for stellar flux prediction.

    Predicts next flux value given history. Transits appear as systematic
    deviations in prediction residuals.
    """

    def __init__(self, d_model=192, n_heads=8, n_layers=6, d_ff=768,
                 dropout=0.1, detrend_ds=8):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(1, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.detrend = DetrendingModule(d_model, detrend_ds)
        self.detrend_ds = detrend_ds
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, 'gelu',
            batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pred_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1))
        self.var_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1))
        self._mask_cache = {}

    def _causal_mask(self, T, device):
        if T not in self._mask_cache:
            self._mask_cache[T] = nn.Transformer.generate_square_subsequent_mask(T, device=device)
        return self._mask_cache[T]

    def forward(self, flux, time, mask=None):
        B, T = flux.shape
        x = self.input_proj(flux.unsqueeze(-1)) + self.time_enc(time)
        if T >= self.detrend_ds * 2:
            x = self.detrend(x)
        kpm = ~mask if mask is not None else None
        x = self.norm(self.transformer(
            x, mask=self._causal_mask(T, flux.device), src_key_padding_mask=kpm))
        pred = self.pred_head(x).squeeze(-1)
        log_var = torch.clamp(self.var_head(x).squeeze(-1), -10, 5)
        return pred, log_var
