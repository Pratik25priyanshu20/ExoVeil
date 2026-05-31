"""MC Dropout for epistemic uncertainty estimation.

At inference, keep dropout active and run T forward passes.
The variance across predictions = epistemic uncertainty (model ignorance).
The mean predicted variance = aleatoric uncertainty (data noise).

High epistemic + low aleatoric = "model genuinely doesn't know" = interesting
Low epistemic + low aleatoric = "model is confident" = likely real detection
High aleatoric = "data is noisy here" = uncertain regardless of model
"""

import numpy as np
import torch


def mc_dropout_inference(
    model,
    flux: torch.Tensor,
    time: torch.Tensor,
    mask: torch.Tensor,
    n_samples: int = 30,
) -> dict:
    """Run MC Dropout inference for decomposed uncertainty.

    Args:
        model: World model with dropout layers.
        flux: (1, seq_len) input flux.
        time: (1, seq_len) timestamps.
        mask: (1, seq_len) padding mask.
        n_samples: Number of MC forward passes.

    Returns:
        Dictionary with mean prediction, aleatoric var, epistemic var.
    """
    model.train()  # Enable dropout

    all_preds = []
    all_log_vars = []

    with torch.no_grad():
        for _ in range(n_samples):
            pred, log_var = model(flux, time, mask)
            all_preds.append(pred.cpu().numpy()[0])
            all_log_vars.append(log_var.cpu().numpy()[0])

    model.eval()

    preds = np.stack(all_preds)      # (n_samples, seq_len)
    log_vars = np.stack(all_log_vars)  # (n_samples, seq_len)

    # Mean prediction
    pred_mean = preds.mean(axis=0)

    # Aleatoric uncertainty: mean of predicted variances
    aleatoric_var = np.exp(log_vars).mean(axis=0)

    # Epistemic uncertainty: variance of predictions across MC samples
    epistemic_var = preds.var(axis=0)

    # Total uncertainty
    total_var = aleatoric_var + epistemic_var

    return {
        "pred_mean": pred_mean,
        "aleatoric_var": aleatoric_var,
        "epistemic_var": epistemic_var,
        "total_var": total_var,
        "all_preds": preds,  # Keep for analysis
    }


def mc_dropout_full_lc(
    model,
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    window_size: int = 512,
    stride: int = 128,
    n_mc_samples: int = 30,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Run MC Dropout over a full light curve in sliding windows.

    Args:
        model: World model.
        time_arr: Full time array.
        flux_arr: Full flux array.
        window_size: Sliding window size.
        stride: Stride between windows.
        n_mc_samples: MC Dropout samples per window.
        device: Torch device.

    Returns:
        Dictionary with arrays for the full light curve.
    """
    T = len(flux_arr)
    pred_sum = np.zeros(T - 1)
    aleatoric_sum = np.zeros(T - 1)
    epistemic_sum = np.zeros(T - 1)
    counts = np.zeros(T - 1)

    model.train()  # Enable dropout

    with torch.no_grad():
        for start in range(0, T - window_size + 1, stride):
            f = torch.tensor(flux_arr[start:start + window_size - 1]).unsqueeze(0).to(device)
            t = torch.tensor(time_arr[start:start + window_size - 1]).unsqueeze(0).to(device)
            m = torch.ones_like(f, dtype=torch.bool)

            # MC Dropout: multiple forward passes
            mc_preds = []
            mc_vars = []
            for _ in range(n_mc_samples):
                pred, log_var = model(f, t, m)
                mc_preds.append(pred.cpu().numpy()[0])
                mc_vars.append(np.exp(log_var.cpu().numpy()[0]))

            mc_preds = np.stack(mc_preds)
            mc_vars = np.stack(mc_vars)

            # Aggregate
            mean_pred = mc_preds.mean(axis=0)
            aleatoric = mc_vars.mean(axis=0)
            epistemic = mc_preds.var(axis=0)

            end = start + window_size - 1
            pred_sum[start:end - 1] += mean_pred[:-1]
            aleatoric_sum[start:end - 1] += aleatoric[:-1]
            epistemic_sum[start:end - 1] += epistemic[:-1]
            counts[start:end - 1] += 1

    model.eval()

    valid = counts > 0
    pred_sum[valid] /= counts[valid]
    aleatoric_sum[valid] /= counts[valid]
    epistemic_sum[valid] /= counts[valid]

    actual = flux_arr[1:]
    time_out = time_arr[1:]
    residual = np.zeros_like(actual)
    residual[valid] = actual[valid] - pred_sum[valid]

    return {
        "time": time_out,
        "actual": actual,
        "predicted": pred_sum,
        "residual": residual,
        "aleatoric_var": aleatoric_sum,
        "epistemic_var": epistemic_sum,
        "total_var": aleatoric_sum + epistemic_sum,
        "valid": valid,
    }


def uncertainty_aware_score(
    residual: np.ndarray,
    aleatoric_var: np.ndarray,
    epistemic_var: np.ndarray,
    valid: np.ndarray,
) -> dict:
    """Compute uncertainty-aware anomaly score.

    Score = |residual| / sqrt(aleatoric_var) * (1 + epistemic_var_normalized)

    - Dividing by aleatoric_var: deep dips in noisy regions score LOWER
    - Multiplying by epistemic_var: unexpected dips (high model uncertainty) score HIGHER
    - Result: shallow but unexpected dips can outscore deep but expected dips

    Also categorizes each detection into uncertainty quadrants:
    - Confident: low aleatoric, low epistemic → likely real
    - Data Limited: high aleatoric, low epistemic → needs better data
    - Model Uncertain: low aleatoric, high epistemic → novel/interesting
    - Ambiguous: high aleatoric, high epistemic → truly uncertain
    """
    scores = np.zeros_like(residual)

    mask = valid & (aleatoric_var > 0)

    # Normalized residual (by aleatoric uncertainty)
    aleatoric_std = np.sqrt(np.maximum(aleatoric_var[mask], 1e-10))
    norm_residual = np.abs(residual[mask]) / aleatoric_std

    # Epistemic boost: higher epistemic = more unexpected
    epi = epistemic_var[mask]
    epi_normalized = epi / (np.median(epi) + 1e-10)
    epistemic_boost = 1.0 + np.clip(epi_normalized, 0, 5)

    scores[mask] = norm_residual * epistemic_boost

    # Focus on negative residuals (dips = transits)
    dip_mask = residual < 0
    scores[~dip_mask] *= 0.1  # Suppress positive residuals

    # Categorize uncertainty
    ale_median = np.median(aleatoric_var[valid])
    epi_median = np.median(epistemic_var[valid])

    categories = np.full(len(residual), "", dtype=object)
    for i in range(len(residual)):
        if not valid[i]:
            categories[i] = "invalid"
            continue
        high_ale = aleatoric_var[i] > ale_median
        high_epi = epistemic_var[i] > epi_median
        if not high_ale and not high_epi:
            categories[i] = "confident"
        elif high_ale and not high_epi:
            categories[i] = "data_limited"
        elif not high_ale and high_epi:
            categories[i] = "model_uncertain"
        else:
            categories[i] = "ambiguous"

    return {
        "scores": scores,
        "categories": categories,
        "ale_median": float(ale_median),
        "epi_median": float(epi_median),
    }
