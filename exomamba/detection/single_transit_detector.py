"""Single-transit detection using world model residuals + matched filtering.

This module provides the detection interface used by the single-transit
injection-recovery experiment (notebook 07 / run_single_depth.py).

Replaces the naive median-comparison approach with:
1. Multi-duration matched filtering on residuals
2. Variance-weighted detection using the model's aleatoric uncertainty
3. Adaptive local noise thresholding (MAD-based)
"""

import numpy as np
import torch

from exomamba.detection.matched_filter_bls import compute_transit_snr


def detect_single_transit(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    model,
    transit_time: float,
    duration_hours: float,
    window_size: int = 512,
    stride: int = 256,
    device: torch.device | None = None,
) -> dict:
    """Detect a single transit event using world model + matched filtering.

    Full pipeline:
    1. Run world model in sliding windows to get predictions + variance
    2. Compute residuals (actual - predicted)
    3. Apply matched filtering with multiple transit durations
    4. Apply variance-weighted filtering using model confidence
    5. Report best SNR across all methods

    Args:
        time_arr: Full light curve time array (float32).
        flux_arr: Full light curve flux array (float32, possibly with injected transit).
        model: Trained TransformerWorldModel (on correct device, eval mode ok — we handle it).
        transit_time: Known injected transit center time (days).
        duration_hours: Known injected transit duration (hours).
        window_size: Sliding window size for inference.
        stride: Stride between windows.
        device: Torch device. If None, inferred from model parameters.

    Returns:
        Dictionary with:
            detected: bool — whether SNR exceeds 3σ
            snr_best: float — best SNR across all methods
            snr_simple: float — naive median comparison SNR (for backward compat)
            snr_matched: float — matched filter SNR
            snr_variance: float — variance-weighted SNR
            depth_ppm: float — estimated transit depth
            method: str — which method produced the best SNR
    """
    if device is None:
        device = next(model.parameters()).device

    T = len(flux_arr)

    # Accumulation arrays for overlapping window predictions
    pred_sum = np.zeros(T - 1, dtype=np.float64)
    var_sum = np.zeros(T - 1, dtype=np.float64)
    counts = np.zeros(T - 1, dtype=np.int32)

    model.eval()
    with torch.no_grad():
        for start in range(0, T - window_size + 1, stride):
            end = start + window_size - 1

            f = torch.tensor(
                flux_arr[start:start + window_size - 1],
                dtype=torch.float32,
            ).unsqueeze(0).to(device)

            t = torch.tensor(
                time_arr[start:start + window_size - 1],
                dtype=torch.float32,
            ).unsqueeze(0).to(device)

            m = torch.ones_like(f, dtype=torch.bool)

            pred, log_var = model(f, t, m)

            pred_np = pred.cpu().numpy()[0]
            var_np = np.exp(log_var.cpu().numpy()[0])

            pred_sum[start:end - 1] += pred_np[:-1]
            var_sum[start:end - 1] += var_np[:-1]
            counts[start:end - 1] += 1

            del f, t, m, pred, log_var

    # Average overlapping windows
    valid = counts > 0
    pred_sum[valid] /= counts[valid]
    var_sum[valid] /= counts[valid]

    # Compute residuals
    actual = flux_arr[1:].astype(np.float64)
    time_out = time_arr[1:]
    residual = np.zeros_like(actual)
    residual[valid] = actual[valid] - pred_sum[valid]

    # Run detection with all methods
    result = compute_transit_snr(
        time=time_out,
        residual=residual,
        predicted_var=var_sum,
        valid=valid,
        transit_time=transit_time,
        duration_hours=duration_hours,
    )

    return result


def detect_single_transit_blind(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    model,
    window_size: int = 512,
    stride: int = 256,
    threshold: float = 3.0,
    device: torch.device | None = None,
) -> list[dict]:
    """Blind single-transit search — no prior knowledge of transit location.

    Runs world model, computes residuals, applies matched filtering across
    the full light curve, and returns all detected events above threshold.

    This is the mode that would be used on real unseen data (e.g., PLATO).

    Args:
        time_arr: Full light curve time array.
        flux_arr: Full light curve flux array.
        model: Trained TransformerWorldModel.
        window_size: Sliding window size.
        stride: Stride between windows.
        threshold: Detection threshold in sigma.
        device: Torch device.

    Returns:
        List of detected event dicts, sorted by SNR (highest first).
    """
    from exomamba.detection.matched_filter_bls import (
        adaptive_threshold,
        detect_events_from_snr,
        variance_weighted_filter,
    )

    if device is None:
        device = next(model.parameters()).device

    T = len(flux_arr)
    pred_sum = np.zeros(T - 1, dtype=np.float64)
    var_sum = np.zeros(T - 1, dtype=np.float64)
    counts = np.zeros(T - 1, dtype=np.int32)

    model.eval()
    with torch.no_grad():
        for start in range(0, T - window_size + 1, stride):
            end = start + window_size - 1

            f = torch.tensor(
                flux_arr[start:start + window_size - 1],
                dtype=torch.float32,
            ).unsqueeze(0).to(device)

            t = torch.tensor(
                time_arr[start:start + window_size - 1],
                dtype=torch.float32,
            ).unsqueeze(0).to(device)

            m = torch.ones_like(f, dtype=torch.bool)
            pred, log_var = model(f, t, m)

            pred_sum[start:end - 1] += pred.cpu().numpy()[0][:-1]
            var_sum[start:end - 1] += np.exp(log_var.cpu().numpy()[0][:-1])
            counts[start:end - 1] += 1

            del f, t, m, pred, log_var

    valid = counts > 0
    pred_sum[valid] /= counts[valid]
    var_sum[valid] /= counts[valid]

    actual = flux_arr[1:].astype(np.float64)
    time_out = time_arr[1:]
    residual = np.zeros_like(actual)
    residual[valid] = actual[valid] - pred_sum[valid]

    # Variance-weighted matched filter on valid residuals
    r_valid = residual[valid]
    v_valid = var_sum[valid]
    t_valid = time_out[valid]

    snr_map, dur_map = variance_weighted_filter(r_valid, v_valid)

    # Adaptive threshold
    local_thresh = adaptive_threshold(r_valid, window=500, k=threshold)

    # Extract events
    events = detect_events_from_snr(t_valid, snr_map, local_thresh)

    # Sort by SNR descending
    events.sort(key=lambda e: e["snr"], reverse=True)

    return events
