"""Improved anomaly scorer with variance normalization and transit shape matching.

Fixes the inverted AUC problem from Phase 3 by:
1. Normalizing residuals by predicted variance (deep-but-expected EBs score lower)
2. Transit shape matching (U-shape planets vs V-shape EBs)
3. Period-folded residual stacking (amplifies periodic transits)
4. Secondary eclipse check (EBs have them, planets usually don't)
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


def variance_normalized_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
    predicted_var: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Normalize residuals by predicted variance.

    Key insight: The model's variance head learns where it expects
    high variability. EBs have deep but predictable dips — the model
    learns to assign high variance to these regions. Real planet transits
    are unexpected — the model assigns LOW variance but the dip still occurs.

    normalized = (actual - predicted) / sqrt(variance)

    High normalized score = anomaly the model DIDN'T expect (planet-like)
    Low normalized score = anomaly the model DID expect (EB-like)
    """
    residual = np.zeros_like(actual)
    normalized = np.zeros_like(actual)

    mask = valid & (predicted_var > 0)
    residual[mask] = actual[mask] - predicted[mask]
    std = np.sqrt(np.maximum(predicted_var[mask], 1e-10))
    normalized[mask] = residual[mask] / std

    return residual, normalized


def transit_shape_score(
    residual: np.ndarray,
    durations: list[int] | None = None,
) -> np.ndarray:
    """Score by transit shape: U-shaped dips score higher than V-shaped.

    Planet transits have flat bottoms (U-shape) due to the planet fully
    covering the stellar disk. EBs have pointed bottoms (V-shape) because
    the eclipse is gradual.

    U-shape metric: flatness of the dip bottom = 1 - (std of bottom / depth)
    Higher flatness = more U-shaped = more planet-like.
    """
    if durations is None:
        durations = [5, 9, 15, 21]

    scores = np.zeros(len(residual))

    for dur in durations:
        if dur * 3 >= len(residual):
            continue

        half = dur
        ingress = dur // 3  # ingress/egress portion

        for i in range(half, len(residual) - half):
            segment = residual[i - half:i + half + 1]

            # Depth: how negative is the center
            center = segment[ingress:-ingress] if ingress > 0 else segment
            depth = -np.mean(center)

            if depth <= 0:
                continue  # Not a dip

            # Flatness: how flat is the bottom (U-shape metric)
            if len(center) > 2:
                flatness = 1.0 - np.std(center) / (depth + 1e-10)
                flatness = max(0, flatness)
            else:
                flatness = 0.5

            # Ingress/egress symmetry
            left_wing = segment[:ingress] if ingress > 0 else segment[:1]
            right_wing = segment[-ingress:] if ingress > 0 else segment[-1:]
            symmetry = 1.0 - abs(np.mean(left_wing) - np.mean(right_wing)) / (depth + 1e-10)
            symmetry = max(0, min(1, symmetry))

            # Combined: depth * flatness * symmetry
            score = depth * flatness * symmetry
            scores[i] = max(scores[i], score)

    return scores


def fold_residuals_at_period(
    time: np.ndarray,
    residual: np.ndarray,
    period: float,
    epoch: float,
    n_bins: int = 201,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold residuals at a given period and bin.

    Stacking periodic transits amplifies the signal. For real planets,
    folded residuals show a clear dip. For noise/artifacts, they average out.

    Returns:
        folded_phase: phase bins
        folded_residual: binned median residual
    """
    phase = ((time - epoch) % period) / period
    phase[phase > 0.5] -= 1.0

    bin_edges = np.linspace(-0.5, 0.5, n_bins + 1)
    binned = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (phase >= bin_edges[i]) & (phase < bin_edges[i + 1])
        if mask.sum() > 0:
            binned[i] = np.median(residual[mask])

    return np.linspace(-0.5, 0.5, n_bins), binned


def folded_transit_depth(
    time: np.ndarray,
    residual: np.ndarray,
    period: float,
    epoch: float,
    duration_hours: float,
) -> dict:
    """Measure transit depth from folded residuals.

    This is the most robust detection metric — it stacks all transits
    to beat down noise and measures the average depth.
    """
    _, folded = fold_residuals_at_period(time, residual, period, epoch)

    # Duration in phase units
    dur_phase = (duration_hours / 24.0) / period
    dur_phase = min(dur_phase, 0.4)  # Cap at 40% of phase

    n_bins = len(folded)
    center = n_bins // 2
    half_dur_bins = max(1, int(dur_phase * n_bins / 2))

    # In-transit bins (centered at phase=0)
    in_start = max(0, center - half_dur_bins)
    in_end = min(n_bins, center + half_dur_bins)
    in_transit = folded[in_start:in_end]

    # Out-of-transit bins
    out_transit = np.concatenate([folded[:in_start], folded[in_end:]])

    if len(in_transit) == 0 or len(out_transit) == 0:
        return {"depth": 0, "snr": 0, "folded": folded}

    depth = np.median(out_transit) - np.median(in_transit)
    noise = np.std(out_transit) if np.std(out_transit) > 0 else 1e-10
    snr = depth / noise

    return {
        "depth": float(depth),
        "snr": float(snr),
        "in_transit_mean": float(np.median(in_transit)),
        "out_transit_mean": float(np.median(out_transit)),
        "folded": folded,
    }


def check_secondary_eclipse(
    time: np.ndarray,
    residual: np.ndarray,
    period: float,
    epoch: float,
) -> float:
    """Check for secondary eclipse at phase 0.5 (half orbit).

    EBs typically have a secondary eclipse. Planets rarely do
    (only hot Jupiters with thermal emission).

    Returns:
        secondary_ratio: depth of secondary / depth of primary.
        High ratio (>0.3) = likely EB. Low ratio (<0.1) = likely planet.
    """
    _, folded = fold_residuals_at_period(time, residual, period, epoch, n_bins=201)
    n = len(folded)
    center = n // 2

    # Primary dip (around phase 0)
    primary_region = folded[center - 10:center + 10]
    primary_depth = -np.min(primary_region) if len(primary_region) > 0 else 0

    # Secondary dip (around phase 0.5 = edges of folded array)
    secondary_region = np.concatenate([folded[:10], folded[-10:]])
    secondary_depth = -np.min(secondary_region) if len(secondary_region) > 0 else 0

    if primary_depth <= 0:
        return 0.0

    return float(secondary_depth / primary_depth)


def score_light_curve_improved(
    time: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    predicted_var: np.ndarray,
    valid: np.ndarray,
    period: float,
    epoch: float,
    duration_hours: float,
) -> dict:
    """Full improved scoring pipeline for a single light curve.

    Combines multiple signals:
    1. Variance-normalized max anomaly (unexpected dips)
    2. Transit shape score (U-shaped = planet-like)
    3. Folded transit depth + SNR (periodic signal strength)
    4. Secondary eclipse check (EB detector)

    Returns combined score and component scores.
    """
    # Step 1: Variance-normalized residuals
    residual, norm_residual = variance_normalized_residuals(
        actual, predicted, predicted_var, valid
    )

    # Step 2: Multi-scale smoothing on normalized residuals
    smoothed = np.zeros_like(norm_residual)
    for scale in [3, 7, 15]:
        if scale < len(norm_residual):
            s = uniform_filter1d(norm_residual, size=scale, mode='nearest')
            smoothed = np.minimum(smoothed, s)  # Most negative

    # Step 3: Transit shape score on raw residuals
    shape_scores = transit_shape_score(residual)

    # Step 4: Folded transit metrics
    folded_metrics = folded_transit_depth(
        time[valid], residual[valid], period, epoch, duration_hours
    )

    # Step 5: Secondary eclipse check
    secondary_ratio = check_secondary_eclipse(
        time[valid], residual[valid], period, epoch
    )

    # === COMBINED SCORE ===
    # Variance-normalized depth (higher = more unexpected)
    max_norm_depth = -np.min(smoothed) if len(smoothed) > 0 else 0
    max_norm_depth = max(0, max_norm_depth)

    # Folded SNR (higher = stronger periodic signal)
    folded_snr = max(0, folded_metrics["snr"])

    # Shape score (higher = more U-shaped)
    max_shape = np.max(shape_scores) if len(shape_scores) > 0 else 0

    # Secondary eclipse penalty (lower is better for planets)
    eb_penalty = max(0, 1.0 - secondary_ratio)

    # Combined: emphasize normalized depth and folded SNR
    combined_score = (
        0.4 * max_norm_depth +
        0.4 * folded_snr +
        0.1 * max_shape * 100 +  # Scale shape score up
        0.1 * eb_penalty * folded_snr  # Bonus for no secondary eclipse
    )

    return {
        "combined_score": float(combined_score),
        "norm_depth": float(max_norm_depth),
        "folded_snr": float(folded_snr),
        "folded_depth_ppm": float(folded_metrics["depth"] * 1e6),
        "shape_score": float(max_shape),
        "secondary_ratio": float(secondary_ratio),
        "eb_penalty": float(eb_penalty),
        "residual": residual,
        "norm_residual": norm_residual,
        "folded": folded_metrics["folded"],
    }
