"""Anomaly detection from world model prediction residuals.

Pipeline:
1. Compute residuals: actual_flux - predicted_flux
2. Multi-scale smoothing: separate transit signals from noise
3. Transit-shape matching: score anomalies by similarity to transit profile
4. Threshold optimization: find optimal detection threshold
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d


def compute_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
    predicted_var: np.ndarray | None = None,
) -> dict:
    """Compute prediction residuals and normalized residuals.

    Args:
        actual: Actual flux values.
        predicted: Predicted flux values from world model.
        predicted_var: Predicted variance (aleatoric uncertainty).

    Returns:
        Dictionary with raw and normalized residuals.
    """
    residual = actual - predicted

    if predicted_var is not None:
        predicted_std = np.sqrt(np.maximum(predicted_var, 1e-10))
        normalized_residual = residual / predicted_std
    else:
        std = np.std(residual)
        normalized_residual = residual / std if std > 0 else residual

    return {
        "residual": residual,
        "normalized_residual": normalized_residual,
    }


def multi_scale_smooth(
    residual: np.ndarray,
    scales: list[int] | None = None,
) -> np.ndarray:
    """Smooth residuals at multiple scales and combine.

    Transit signals have durations from ~1 to ~12 hours. At Kepler's
    30-min cadence, that's ~2 to ~24 data points. We smooth at multiple
    scales to detect transits of different durations.

    Args:
        residual: Raw residual array.
        scales: Smoothing window sizes (in data points). Default covers
                typical transit durations at 30-min cadence.

    Returns:
        Combined smoothed residual (minimum across scales at each point,
        since transits are negative dips).
    """
    if scales is None:
        scales = [3, 7, 15, 25]  # ~1.5h, ~3.5h, ~7.5h, ~12.5h at 30-min cadence

    smoothed_all = []
    for scale in scales:
        if scale >= len(residual):
            continue
        smoothed = uniform_filter1d(residual, size=scale, mode="nearest")
        smoothed_all.append(smoothed)

    if len(smoothed_all) == 0:
        return residual

    # Take the minimum (most negative) across scales at each point
    # Transits are negative dips, so the scale that best matches
    # the transit duration will produce the strongest negative signal
    stacked = np.stack(smoothed_all, axis=0)
    return np.min(stacked, axis=0)


def box_transit_template(duration_points: int) -> np.ndarray:
    """Create a simple box-shaped transit template.

    Args:
        duration_points: Transit duration in number of data points.

    Returns:
        Template array (negative box with unit depth).
    """
    template = np.zeros(duration_points * 3)
    start = duration_points
    end = duration_points * 2
    template[start:end] = -1.0
    return template


def transit_shape_score(
    residual: np.ndarray,
    durations: list[int] | None = None,
) -> np.ndarray:
    """Score each point by similarity to a transit-shaped dip.

    Uses matched filtering: correlate the residual with box-shaped
    transit templates of different durations.

    Args:
        residual: Smoothed residual array.
        durations: Transit durations to test (in data points).

    Returns:
        Score array (higher = more transit-like). Combines depth and shape.
    """
    if durations is None:
        durations = [3, 5, 7, 11, 15, 21]  # Various transit durations

    scores = np.zeros(len(residual))

    for dur in durations:
        if dur * 3 >= len(residual):
            continue

        template = box_transit_template(dur)
        half_template = len(template) // 2

        # Sliding correlation
        for i in range(half_template, len(residual) - half_template):
            segment = residual[i - half_template:i + half_template + 1]
            if len(segment) != len(template):
                continue

            # Correlation with template (higher = more transit-like)
            seg_norm = segment - segment.mean()
            tmpl_norm = template - template.mean()

            denom = np.sqrt(np.sum(seg_norm ** 2) * np.sum(tmpl_norm ** 2))
            if denom > 0:
                corr = np.sum(seg_norm * tmpl_norm) / denom
            else:
                corr = 0

            # Also consider depth (more negative = stronger signal)
            depth = -residual[i]  # Positive for transit dips

            # Combined score: shape match * depth
            combined = max(0, corr) * max(0, depth)
            scores[i] = max(scores[i], combined)

    return scores


def detect_transit_events(
    time: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    min_separation_days: float = 0.5,
) -> list[dict]:
    """Detect individual transit events from anomaly scores.

    Groups consecutive above-threshold points into events and
    picks the peak of each event.

    Args:
        time: Time array (days).
        scores: Anomaly score array.
        threshold: Detection threshold.
        min_separation_days: Minimum separation between events.

    Returns:
        List of detected events with time, score, duration.
    """
    above = scores > threshold
    if not above.any():
        return []

    # Find contiguous regions
    events = []
    in_event = False
    event_start = 0

    for i in range(len(above)):
        if above[i] and not in_event:
            event_start = i
            in_event = True
        elif not above[i] and in_event:
            # End of event
            event_end = i
            peak_idx = event_start + np.argmax(scores[event_start:event_end])
            events.append({
                "time": float(time[peak_idx]),
                "score": float(scores[peak_idx]),
                "start_idx": event_start,
                "end_idx": event_end,
                "peak_idx": int(peak_idx),
                "duration_points": event_end - event_start,
            })
            in_event = False

    # Handle event at end
    if in_event:
        peak_idx = event_start + np.argmax(scores[event_start:])
        events.append({
            "time": float(time[peak_idx]),
            "score": float(scores[peak_idx]),
            "start_idx": event_start,
            "end_idx": len(scores),
            "peak_idx": int(peak_idx),
            "duration_points": len(scores) - event_start,
        })

    # Merge events that are too close
    if len(events) <= 1:
        return events

    merged = [events[0]]
    for evt in events[1:]:
        if evt["time"] - merged[-1]["time"] < min_separation_days:
            # Keep the stronger event
            if evt["score"] > merged[-1]["score"]:
                merged[-1] = evt
        else:
            merged.append(evt)

    return merged


def score_light_curve(
    time: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    predicted_var: np.ndarray | None = None,
    smooth_scales: list[int] | None = None,
    transit_durations: list[int] | None = None,
) -> dict:
    """Full anomaly detection pipeline for a single light curve.

    Args:
        time: Time array.
        actual: Actual flux.
        predicted: Predicted flux from world model.
        predicted_var: Predicted variance (optional).
        smooth_scales: Multi-scale smoothing windows.
        transit_durations: Transit duration templates.

    Returns:
        Dictionary with residuals, smoothed residuals, scores, and detected events.
    """
    # Step 1: Residuals
    res = compute_residuals(actual, predicted, predicted_var)

    # Step 2: Multi-scale smoothing
    smoothed = multi_scale_smooth(res["residual"], smooth_scales)

    # Step 3: Transit shape scoring
    scores = transit_shape_score(smoothed, transit_durations)

    return {
        "residual": res["residual"],
        "normalized_residual": res["normalized_residual"],
        "smoothed_residual": smoothed,
        "transit_scores": scores,
    }


def optimize_threshold(
    all_scores: list[np.ndarray],
    all_times: list[np.ndarray],
    all_labels: list[int],
    transit_params: list[dict],
    n_thresholds: int = 100,
) -> dict:
    """Find optimal detection threshold on labeled data.

    A true positive = detected event within transit_duration of a known
    transit time. A false positive = detected event not near any transit.

    Args:
        all_scores: List of score arrays (one per light curve).
        all_times: List of time arrays.
        all_labels: Labels (1=planet, 0=FP).
        transit_params: List of dicts with 'period', 'epoch', 'duration' per LC.
        n_thresholds: Number of thresholds to test.

    Returns:
        Dictionary with optimal threshold, precision, recall, F1.
    """
    # Collect all scores to determine threshold range
    flat_scores = np.concatenate([s[s > 0] for s in all_scores if (s > 0).any()])
    if len(flat_scores) == 0:
        return {"threshold": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    thresholds = np.linspace(np.percentile(flat_scores, 10), np.percentile(flat_scores, 99), n_thresholds)

    best_f1 = 0
    best_result = {}

    for thresh in thresholds:
        tp, fp, fn = 0, 0, 0

        for i, (scores, times, label, params) in enumerate(
            zip(all_scores, all_times, all_labels, transit_params)
        ):
            events = detect_transit_events(times, scores, thresh)

            if label == 1:
                # Planet: check if any event matches a known transit
                period = params["period"]
                epoch = params["epoch"]
                duration_days = params["duration"] / 24.0

                transit_times = epoch + np.arange(-200, 600) * period
                transit_times = transit_times[
                    (transit_times >= times.min()) & (transit_times <= times.max())
                ]

                matched = False
                for evt in events:
                    for tt in transit_times:
                        if abs(evt["time"] - tt) < duration_days:
                            matched = True
                            break
                    if matched:
                        break

                if matched:
                    tp += 1
                else:
                    fn += 1

                # Count unmatched events as FP
                for evt in events:
                    is_match = any(
                        abs(evt["time"] - tt) < duration_days for tt in transit_times
                    )
                    if not is_match:
                        fp += 1
            else:
                # FP star: any detection is a false positive
                fp += len(events)

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)

        if f1 > best_f1:
            best_f1 = f1
            best_result = {
                "threshold": float(thresh),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }

    return best_result
