"""Transit anomaly detection from world model predictions.

Core modules (numpy/scipy only — no torch required):
- anomaly_scorer: Multi-scale smoothing + transit shape matching
- improved_scorer: Variance normalization + U-shape scoring + EB checks
- matched_filter_bls: Matched filtering for single-transit detection

GPU module (requires torch):
- single_transit_detector: Full pipeline wrapping model inference + detection
"""

from exomamba.detection.anomaly_scorer import (
    compute_residuals,
    detect_transit_events,
    multi_scale_smooth,
    score_light_curve,
    transit_shape_score,
)
from exomamba.detection.matched_filter_bls import (
    adaptive_threshold,
    compute_transit_snr,
    detect_events_from_snr,
    matched_filter_transit,
    variance_weighted_filter,
)

# single_transit_detector requires torch — import on demand
__all__ = [
    "compute_residuals", "detect_transit_events", "multi_scale_smooth",
    "score_light_curve", "transit_shape_score",
    "adaptive_threshold", "compute_transit_snr", "detect_events_from_snr",
    "matched_filter_transit", "variance_weighted_filter",
]
