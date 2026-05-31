"""Matched filtering for single-transit detection on world model residuals.

The world model removes stellar variability, leaving residuals where transits
appear as localized negative dips. This module applies optimal matched filtering
to extract those dips with maximum SNR.

Key insight: BLS on raw light curves fights stellar variability. BLS on world
model residuals only fights photon noise — dramatically higher sensitivity.

Three detection modes:
1. matched_filter_transit: Convolve with box templates at multiple durations
2. variance_weighted_filter: Weight by inverse predicted variance (model confidence)
3. Combined: Best of both, with adaptive local thresholding
"""

import numpy as np
from scipy.signal import fftconvolve


def _box_template(n_points: int) -> np.ndarray:
    """Unit-depth box transit template (negative dip, zero-mean).

    Template is a box of -1s centered in a window of 0s, then mean-subtracted
    so the matched filter is unbiased.
    """
    template = np.zeros(n_points * 3)
    template[n_points:n_points * 2] = -1.0
    template -= template.mean()
    return template


def _rolling_mad(arr: np.ndarray, window: int) -> np.ndarray:
    """Rolling Median Absolute Deviation — robust noise estimator.

    MAD is insensitive to the transit dip itself (unlike std which is
    biased upward by the signal we're trying to detect).
    """
    half_w = window // 2
    n = len(arr)
    mad = np.full(n, np.nan)

    # Vectorized rolling window via stride tricks for speed
    if n < window:
        med = np.median(arr)
        return np.full(n, np.median(np.abs(arr - med)))

    # Compute in chunks for memory efficiency
    for i in range(n):
        lo = max(0, i - half_w)
        hi = min(n, i + half_w + 1)
        segment = arr[lo:hi]
        med = np.median(segment)
        mad[i] = np.median(np.abs(segment - med))

    # Convert MAD to sigma-equivalent: σ ≈ 1.4826 * MAD for Gaussian
    mad *= 1.4826
    # Floor at tiny value to prevent division by zero
    mad = np.maximum(mad, 1e-10)
    return mad


def matched_filter_transit(
    residual: np.ndarray,
    durations_points: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply matched filtering with box transit templates.

    Convolves the residual time series with zero-mean box templates of
    multiple durations. The convolution output at each point is the
    unnormalized detection statistic — higher magnitude = stronger match.

    Args:
        residual: Prediction residuals (actual - predicted).
        durations_points: Transit durations in data points.
            Default covers 1.5-12 hours at 30-min Kepler cadence.

    Returns:
        (snr_map, best_duration_map): Arrays of shape (len(residual),)
            snr_map: Best SNR across all durations at each point.
            best_duration_map: Which duration produced the best SNR.
    """
    if durations_points is None:
        durations_points = [3, 5, 7, 9, 13, 17, 25]

    n = len(residual)
    snr_map = np.zeros(n)
    best_dur_map = np.zeros(n, dtype=int)

    for dur in durations_points:
        if dur * 3 >= n:
            continue

        template = _box_template(dur)
        template_len = len(template)

        # Matched filter via FFT convolution (O(N log N))
        conv = fftconvolve(residual, template[::-1], mode='same')

        # Normalize by template energy and local noise
        template_energy = np.sqrt(np.sum(template ** 2))
        if template_energy > 0:
            conv /= template_energy

        # Normalize by local MAD noise estimate
        # Use window = 10x transit duration to exclude the transit itself
        noise_window = max(dur * 10, 100)
        local_noise = _rolling_mad(residual, noise_window)
        # Scale noise by sqrt(duration) because the matched filter averages
        # over 'dur' points, reducing noise by sqrt(dur)
        effective_noise = local_noise / np.sqrt(dur)

        snr = np.abs(conv) / np.maximum(effective_noise * template_energy, 1e-10)

        # We want negative dips (transits), so only count where conv < 0
        # (template is negative, so convolution with a dip is negative)
        transit_mask = conv < 0
        snr_transit = np.where(transit_mask, snr, 0)

        # Update best SNR map
        better = snr_transit > snr_map
        snr_map[better] = snr_transit[better]
        best_dur_map[better] = dur

    return snr_map, best_dur_map


def variance_weighted_filter(
    residual: np.ndarray,
    predicted_var: np.ndarray,
    durations_points: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Variance-weighted matched filter using model's aleatoric uncertainty.

    The world model's variance head learns WHERE it expects high noise.
    Points with low predicted variance are high-confidence — a dip there
    is more significant. Points with high predicted variance are noisy —
    a dip there is less surprising.

    weight[t] = 1 / sqrt(predicted_var[t])

    This makes the filter MORE sensitive in quiet regions and LESS
    sensitive in noisy regions — exactly what we want.

    Args:
        residual: Prediction residuals.
        predicted_var: Model's predicted variance (from exp(log_var) head).
        durations_points: Transit durations in data points.

    Returns:
        (snr_map, best_duration_map): Same format as matched_filter_transit.
    """
    if durations_points is None:
        durations_points = [3, 5, 7, 9, 13, 17, 25]

    n = len(residual)
    snr_map = np.zeros(n)
    best_dur_map = np.zeros(n, dtype=int)

    # Compute inverse-variance weights
    safe_var = np.maximum(predicted_var, 1e-10)
    weights = 1.0 / np.sqrt(safe_var)
    # Normalize weights to have median 1 (preserves scale)
    med_w = np.median(weights)
    if med_w > 0:
        weights /= med_w

    # Weighted residual
    weighted_residual = residual * weights

    for dur in durations_points:
        if dur * 3 >= n:
            continue

        template = _box_template(dur)

        # Matched filter on weighted residual
        conv = fftconvolve(weighted_residual, template[::-1], mode='same')
        template_energy = np.sqrt(np.sum(template ** 2))
        if template_energy > 0:
            conv /= template_energy

        # Noise estimate on weighted residual
        noise_window = max(dur * 10, 100)
        local_noise = _rolling_mad(weighted_residual, noise_window)
        effective_noise = local_noise / np.sqrt(dur)

        snr = np.abs(conv) / np.maximum(effective_noise * template_energy, 1e-10)

        transit_mask = conv < 0
        snr_transit = np.where(transit_mask, snr, 0)

        better = snr_transit > snr_map
        snr_map[better] = snr_transit[better]
        best_dur_map[better] = dur

    return snr_map, best_dur_map


def adaptive_threshold(
    residual: np.ndarray,
    window: int = 500,
    k: float = 3.0,
) -> np.ndarray:
    """Local adaptive detection threshold using MAD.

    Instead of a single global threshold (which is dominated by the
    noisiest regions), compute a local threshold at each point.
    Regions with lower noise get a tighter threshold — making shallow
    transits detectable in quiet stellar regions.

    Args:
        residual: Residual array.
        window: Window size for local noise estimation.
        k: Number of MAD-sigma for threshold (3.0 = 99.7% Gaussian).

    Returns:
        threshold: Array of local thresholds.
    """
    local_noise = _rolling_mad(residual, window)
    return k * local_noise


def detect_events_from_snr(
    time: np.ndarray,
    snr_map: np.ndarray,
    threshold: float | np.ndarray = 3.0,
    min_separation_days: float = 0.5,
) -> list[dict]:
    """Extract discrete transit events from an SNR map.

    Groups consecutive above-threshold points and picks the peak of each.

    Args:
        time: Time array.
        snr_map: SNR map from matched filtering.
        threshold: Detection threshold (scalar or per-point adaptive array).
        min_separation_days: Minimum time between distinct events.

    Returns:
        List of event dicts with time, snr, index.
    """
    if isinstance(threshold, np.ndarray):
        above = snr_map > threshold
    else:
        above = snr_map > threshold

    if not above.any():
        return []

    # Find contiguous above-threshold regions
    events = []
    in_event = False
    start = 0

    for i in range(len(above)):
        if above[i] and not in_event:
            start = i
            in_event = True
        elif not above[i] and in_event:
            peak = start + np.argmax(snr_map[start:i])
            events.append({
                "time": float(time[peak]),
                "snr": float(snr_map[peak]),
                "peak_idx": int(peak),
                "start_idx": start,
                "end_idx": i,
                "duration_points": i - start,
            })
            in_event = False

    if in_event:
        peak = start + np.argmax(snr_map[start:])
        events.append({
            "time": float(time[peak]),
            "snr": float(snr_map[peak]),
            "peak_idx": int(peak),
            "start_idx": start,
            "end_idx": len(snr_map),
            "duration_points": len(snr_map) - start,
        })

    # Merge events closer than min_separation
    if len(events) <= 1:
        return events

    merged = [events[0]]
    for evt in events[1:]:
        if evt["time"] - merged[-1]["time"] < min_separation_days:
            if evt["snr"] > merged[-1]["snr"]:
                merged[-1] = evt
        else:
            merged.append(evt)

    return merged


def compute_transit_snr(
    time: np.ndarray,
    residual: np.ndarray,
    predicted_var: np.ndarray | None,
    valid: np.ndarray,
    transit_time: float,
    duration_hours: float,
    cadence_minutes: float = 29.4,
) -> dict:
    """Compute detection SNR for a known transit location using all methods.

    This is the main entry point for the single-transit experiment where
    we know where the transit was injected and want to measure how well
    the detection works.

    Args:
        time: Time array (days).
        residual: World model residuals (actual - predicted).
        predicted_var: Model's predicted variance (None to skip variance weighting).
        valid: Boolean mask for valid (non-padded) points.
        transit_time: Known transit center time (days).
        duration_hours: Known transit duration (hours).
        cadence_minutes: Observation cadence.

    Returns:
        Dictionary with SNR from multiple methods and detection decisions.
    """
    # Work on valid points only
    t = time[valid]
    r = residual[valid]
    pv = predicted_var[valid] if predicted_var is not None else None

    dur_days = duration_hours / 24.0
    dur_points = max(2, int(duration_hours * 60 / cadence_minutes))

    # --- Method 1: Simple median comparison (baseline, matches current code) ---
    in_transit = np.abs(t - transit_time) < dur_days
    out_transit = np.abs(t - transit_time) >= dur_days

    if in_transit.sum() == 0 or out_transit.sum() < 10:
        return {"detected": False, "snr_best": 0.0, "snr_simple": 0.0,
                "snr_matched": 0.0, "snr_variance": 0.0, "depth_ppm": 0.0}

    mi = float(np.median(r[in_transit]))
    mo = float(np.median(r[out_transit]))
    so = float(np.std(r[out_transit]))
    snr_simple = (mo - mi) / so if so > 0 else 0.0

    # --- Method 2: Matched filter (multi-duration) ---
    test_durations = [max(2, dur_points // 2), dur_points,
                      min(len(r) // 4, dur_points * 2)]
    test_durations = sorted(set(d for d in test_durations if d * 3 < len(r)))

    if len(test_durations) == 0:
        test_durations = [dur_points]

    snr_mf_map, _ = matched_filter_transit(r, test_durations)

    # Get SNR at the transit location
    transit_idx = np.argmin(np.abs(t - transit_time))
    # Search within ±duration of expected location
    search_lo = max(0, transit_idx - dur_points)
    search_hi = min(len(r), transit_idx + dur_points + 1)
    snr_matched = float(np.max(snr_mf_map[search_lo:search_hi]))

    # --- Method 3: Variance-weighted matched filter ---
    snr_variance = 0.0
    if pv is not None:
        snr_vw_map, _ = variance_weighted_filter(r, pv, test_durations)
        snr_variance = float(np.max(snr_vw_map[search_lo:search_hi]))

    # --- Best SNR across all methods ---
    snr_best = max(snr_simple, snr_matched, snr_variance)

    # --- Depth estimate ---
    depth_ppm = float((mo - mi) * 1e6) if so > 0 else 0.0

    return {
        "detected": snr_best > 3.0,
        "snr_best": snr_best,
        "snr_simple": snr_simple,
        "snr_matched": snr_matched,
        "snr_variance": snr_variance,
        "depth_ppm": depth_ppm,
        "method": ("variance" if snr_variance == snr_best else
                   "matched" if snr_matched == snr_best else "simple"),
    }
