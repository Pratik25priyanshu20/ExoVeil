"""Transit detection via matched filtering on world model residuals."""

import numpy as np
from scipy.signal import fftconvolve, savgol_filter


def preprocess(time, flux):
    """Clean and detrend a light curve."""
    for _ in range(3):
        med, std = np.median(flux), np.std(flux)
        if std == 0:
            break
        m = np.abs(flux - med) < 5 * std
        time, flux = time[m], flux[m]

    cadence_min = np.median(np.diff(time)) * 24 * 60 if len(time) > 2 else 29.4
    w = int(48 * 60 / max(cadence_min, 0.5))
    w = w if w % 2 == 1 else w + 1
    w = min(w, len(flux))
    w = w if w % 2 == 1 else w - 1

    if w >= 5:
        tr = savgol_filter(flux, w, 2)
        tr[tr == 0] = np.median(flux)
        flux = flux / tr
    else:
        med = np.median(flux)
        flux = flux / med if med != 0 else flux

    return time, flux


def _box_template(n_pts):
    t = np.zeros(n_pts * 3)
    t[n_pts:n_pts * 2] = -1.0
    t -= t.mean()
    return t


def _rolling_mad(arr, window):
    hw = window // 2
    n = len(arr)
    if n < window:
        med = np.median(arr)
        return np.full(n, max(np.median(np.abs(arr - med)) * 1.4826, 1e-10))
    mad = np.empty(n)
    for i in range(n):
        seg = arr[max(0, i - hw):min(n, i + hw + 1)]
        mad[i] = np.median(np.abs(seg - np.median(seg)))
    return np.maximum(mad * 1.4826, 1e-10)


def detect_events(residual, variance, time, threshold=4.0,
                  durations=[3, 5, 7, 9, 13, 17, 25]):
    """Detect transit-like events in world model residuals.

    Args:
        residual: Prediction residuals (actual - predicted).
        variance: Predicted variance from world model.
        time: Time array.
        threshold: Detection threshold in sigma.
        durations: Transit durations to test (in data points).

    Returns:
        List of event dicts sorted by SNR.
    """
    # Variance-weighted residual
    sv = np.maximum(variance, 1e-10)
    w = 1.0 / np.sqrt(sv)
    mw = np.median(w)
    if mw > 0:
        w /= mw
    wr = residual * w

    events = []
    for dur in durations:
        if dur * 3 >= len(wr):
            continue
        tmpl = _box_template(dur)
        conv = fftconvolve(wr, tmpl[::-1], mode='same')
        te = np.sqrt(np.sum(tmpl ** 2))
        if te > 0:
            conv /= te
        nw = max(dur * 10, 100)
        ln = _rolling_mad(wr, nw) / np.sqrt(dur)
        snr = np.abs(conv) / np.maximum(ln * te, 1e-10)
        snr = np.where(conv < 0, snr, 0)

        above = snr > threshold
        if not above.any():
            continue

        in_event = False
        start_i = 0
        for i in range(len(above)):
            if above[i] and not in_event:
                start_i = i
                in_event = True
            elif not above[i] and in_event:
                peak = start_i + np.argmax(snr[start_i:i])
                events.append({
                    'time': float(time[peak]),
                    'snr': float(snr[peak]),
                    'duration_pts': dur,
                    'depth_ppm': float(-residual[peak] * 1e6),
                })
                in_event = False
        if in_event:
            peak = start_i + np.argmax(snr[start_i:])
            events.append({
                'time': float(time[peak]),
                'snr': float(snr[peak]),
                'duration_pts': dur,
                'depth_ppm': float(-residual[peak] * 1e6),
            })

    if not events:
        return []

    # Deduplicate: merge within 0.5 days
    events.sort(key=lambda e: e['time'])
    merged = [events[0]]
    for e in events[1:]:
        if e['time'] - merged[-1]['time'] < 0.5:
            if e['snr'] > merged[-1]['snr']:
                merged[-1] = e
        else:
            merged.append(e)

    merged = [e for e in merged if e['snr'] >= threshold]
    merged.sort(key=lambda e: e['snr'], reverse=True)
    return merged[:20]
