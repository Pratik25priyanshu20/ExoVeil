"""ExoVeil — main interface for transit detection."""

import os
from pathlib import Path

import numpy as np
import torch

from exoveil.model import TransformerWorldModel
from exoveil.detect import preprocess, detect_events
from exoveil.download import download_kepler, download_tess

# Default cache directory
CACHE_DIR = Path.home() / '.exoveil'
WEIGHTS_URL = "https://huggingface.co/pratik-250620/Exoveil/resolve/main/best_masked_model.pt"


class ExoVeil:
    """World-model transit detection system.

    Learns what a star's brightness should look like, then flags
    when reality disagrees. Detects single-transit events that
    phase-folding-dependent systems cannot find.

    Example:
        model = ExoVeil.from_pretrained()
        results = model.detect("KIC 11812062")
        print(results['events'])
    """

    def __init__(self, model, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()
        self.window_size = 512
        self.stride = 256

    @classmethod
    def from_pretrained(cls, checkpoint_path=None, device=None):
        """Load pretrained ExoVeil model.

        Args:
            checkpoint_path: Path to .pt checkpoint. If None, downloads from HuggingFace.
            device: Torch device. Auto-detects GPU if available.

        Returns:
            ExoVeil instance ready for detection.
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if checkpoint_path is None:
            checkpoint_path = CACHE_DIR / 'best_masked_model.pt'
            if not checkpoint_path.exists():
                print("Downloading pretrained model...")
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                try:
                    import requests
                    r = requests.get(WEIGHTS_URL, stream=True, timeout=120)
                    r.raise_for_status()
                    with open(checkpoint_path, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    print(f"Model saved to {checkpoint_path}")
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to download model: {e}\n"
                        f"Download manually from {WEIGHTS_URL} and pass checkpoint_path="
                    )

        ck = torch.load(checkpoint_path, map_location=device)
        cfg = ck.get('config', {})
        d_model = cfg.get('d_model', 192)
        n_layers = cfg.get('n_layers', 6)
        d_ff = cfg.get('d_ff', 768)

        model = TransformerWorldModel(d_model, 8, n_layers, d_ff, 0.1, 8)
        model.load_state_dict(ck['model'])
        print(f"ExoVeil loaded: {sum(p.numel() for p in model.parameters()):,} params (v0.1.0)")

        return cls(model, device)

    def _run_inference(self, time_arr, flux_arr):
        """Run world model on a light curve, return residuals + variance."""
        T = len(flux_arr)
        pred_sum = np.zeros(T - 1, dtype=np.float64)
        var_sum = np.zeros(T - 1, dtype=np.float64)
        counts = np.zeros(T - 1, dtype=np.int32)

        self.model.eval()
        with torch.no_grad():
            for start in range(0, T - self.window_size + 1, self.stride):
                f = torch.tensor(flux_arr[start:start + self.window_size - 1],
                                 dtype=torch.float32).unsqueeze(0).to(self.device)
                t = torch.tensor(time_arr[start:start + self.window_size - 1],
                                 dtype=torch.float32).unsqueeze(0).to(self.device)
                m = torch.ones_like(f, dtype=torch.bool)
                pred, log_var = self.model(f, t, m)
                end = start + self.window_size - 1
                pred_sum[start:end - 1] += pred.cpu().numpy()[0][:-1]
                var_sum[start:end - 1] += np.exp(log_var.cpu().numpy()[0][:-1])
                counts[start:end - 1] += 1
                del f, t, m, pred, log_var

        valid = counts > 0
        pred_sum[valid] /= counts[valid]
        var_sum[valid] /= counts[valid]

        actual = flux_arr[1:].astype(np.float64)
        residual = np.zeros_like(actual)
        residual[valid] = actual[valid] - pred_sum[valid]

        return residual[valid], var_sum[valid], time_arr[1:][valid], pred_sum[valid]

    def detect(self, target, threshold=5.0, mission='auto', cache_dir=None):
        """Detect transit events in a star's light curve.

        Args:
            target: Star identifier. Options:
                - "KIC 11812062" or 11812062 (Kepler)
                - "TIC 25155310" (TESS)
                - Dict with 'time' and 'flux' arrays (raw data)
            threshold: Detection threshold in sigma (default 4.0).
            mission: 'kepler', 'tess', or 'auto' (detect from target format).
            cache_dir: Directory to cache downloaded light curves.

        Returns:
            Dict with 'events', 'residual', 'predicted', 'time', 'n_events'.
        """
        if cache_dir is None:
            cache_dir = CACHE_DIR / 'light_curves'

        # Get light curve data
        if isinstance(target, dict):
            time_arr = np.asarray(target['time'], dtype=np.float64)
            flux_arr = np.asarray(target['flux'], dtype=np.float64)
        else:
            target_str = str(target).strip()
            if target_str.upper().startswith('TIC') or mission == 'tess':
                tic_id = int(target_str.upper().replace('TIC', '').strip())
                data = download_tess(tic_id, cache_dir=cache_dir)
            else:
                kic_id = int(target_str.upper().replace('KIC', '').strip())
                data = download_kepler(kic_id, cache_dir=cache_dir)
            time_arr = data['time']
            flux_arr = data['flux']

        # Preprocess
        time_arr, flux_arr = preprocess(time_arr, flux_arr)

        if len(time_arr) < self.window_size * 2:
            return {'events': [], 'n_events': 0, 'error': 'Light curve too short'}

        # Run world model
        residual, variance, time_out, predicted = self._run_inference(
            time_arr.astype(np.float32), flux_arr.astype(np.float32))

        # Detect events
        events = detect_events(residual, variance, time_out, threshold=threshold)

        # Fix depth display (absolute value) + add uncertainty categories
        ale_med = np.median(variance)
        for evt in events:
            evt['depth_ppm'] = abs(evt['depth_ppm'])
            idx = np.argmin(np.abs(time_out - evt['time']))
            ale = variance[idx]
            evt['aleatoric'] = float(ale)
            if ale < ale_med:
                evt['uncertainty_category'] = 'confident'
            else:
                evt['uncertainty_category'] = 'data_limited'

        return {
            'events': events,
            'n_events': len(events),
            'time': time_out,
            'residual': residual,
            'predicted': predicted,
            'variance': variance,
        }

    def detect_from_array(self, time, flux, threshold=5.0):
        """Detect transits from raw time/flux arrays.

        Args:
            time: Time array (days).
            flux: Flux array (normalized around 1.0).
            threshold: Detection threshold in sigma.

        Returns:
            Same as detect().
        """
        return self.detect({'time': time, 'flux': flux}, threshold=threshold)

    def plot(self, target, threshold=4.0, **kwargs):
        """Detect and plot results for a star.

        Args:
            target: Star identifier (same as detect()).
            threshold: Detection threshold.
        """
        import matplotlib.pyplot as plt

        results = self.detect(target, threshold=threshold, **kwargs)

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        t = results['time']
        axes[0].plot(t, results['predicted'] + results['residual'], 'k.', ms=0.5, alpha=0.3)
        axes[0].set_ylabel('Flux')
        axes[0].set_title(f'{target} — {results["n_events"]} events detected')

        axes[1].plot(t, results['residual'], 'b.', ms=0.5, alpha=0.3)
        axes[1].axhline(0, color='gray', ls='--', lw=0.5)
        axes[1].set_ylabel('Residual')

        axes[2].plot(t, np.sqrt(results['variance']), 'r-', lw=0.5, alpha=0.5)
        axes[2].set_ylabel('Predicted Std')
        axes[2].set_xlabel('Time (days)')

        for evt in results['events']:
            for ax in axes:
                ax.axvline(evt['time'], color='orange', alpha=0.5, lw=1)

        plt.tight_layout()
        plt.show()

        return results
