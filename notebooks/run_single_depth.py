"""Single-transit experiment for ONE depth. No batman — pure numpy + GPU. No segfault.

v2: Uses matched filtering + variance-weighted detection instead of naive
median comparison. The model's variance head is now used (was discarded in v1).
"""
import sys, gc, json, random, warnings, os
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import savgol_filter, fftconvolve
warnings.filterwarnings('ignore')

DEPTH = int(sys.argv[1])
SEED = 42; random.seed(SEED + DEPTH); np.random.seed(SEED + DEPTH); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LC_DIR = Path('/home/jovyan/vault/ExoPlanet/data/raw/light_curves')
CHECKPOINT_DIR = Path('/home/jovyan/vault/ExoPlanet/notebooks/checkpoints')
RESULTS_DIR = Path('results_single_transit')
RESULTS_DIR.mkdir(exist_ok=True)

WINDOW_SIZE = 512; STRIDE = 256
DETECTION_THRESHOLD_SIGMA = 3.0
TEST_DURATIONS = [3.0, 6.0, 9.0, 12.0]

def preprocess(time, flux):
    for _ in range(3):
        med, std = np.median(flux), np.std(flux)
        if std == 0: break
        m = np.abs(flux - med) < 5 * std; time, flux = time[m], flux[m]
    w = int(48 * 60 / 29.4); w = w if w % 2 == 1 else w + 1
    w = min(w, len(flux)); w = w if w % 2 == 1 else w - 1
    if w >= 5:
        tr = savgol_filter(flux, w, 2); tr[tr == 0] = np.median(flux); flux = flux / tr
    else:
        flux = flux / np.median(flux) if np.median(flux) != 0 else flux
    return time, flux

# === Load hosts ===
host_lcs = []
for sp in sorted(LC_DIR.glob('kic_*.npz'))[:300]:
    try:
        d = np.load(sp)
        t, f = preprocess(d['time'].astype(np.float64), d['flux'].astype(np.float64))
        if len(t) > WINDOW_SIZE * 3:
            host_lcs.append({'kepid': int(sp.stem.split('_')[1]),
                           'time': t.astype(np.float32), 'flux': f.astype(np.float32)})
    except:
        continue
    if len(host_lcs) >= 200:
        break
print(f'Loaded {len(host_lcs)} hosts | Device: {device}')

# === Load world model ===
class ContinuousTimeEncoding(nn.Module):
    def __init__(self, d_model, n_freq=16):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_freq) * 0.01)
        self.phase = nn.Parameter(torch.zeros(n_freq))
        self.proj = nn.Linear(n_freq * 2, d_model)
    def forward(self, time):
        t = time.unsqueeze(-1); a = t * self.freq + self.phase
        return self.proj(torch.cat([torch.sin(a), torch.cos(a)], dim=-1))

class DetrendingModule(nn.Module):
    def __init__(self, d_model, downsample=16):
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
    def __init__(self, d_model=128, n_heads=8, n_layers=4, d_ff=512, dropout=0.1, detrend_ds=16):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.detrend = DetrendingModule(d_model, detrend_ds)
        self.detrend_ds = detrend_ds
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, 'gelu',
                                          batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pred_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                       nn.Linear(d_model // 2, 1))
        self.var_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                      nn.Linear(d_model // 2, 1))
        self._mc = {}
    def _cm(self, T, dev):
        if T not in self._mc:
            self._mc[T] = nn.Transformer.generate_square_subsequent_mask(T, device=dev)
        return self._mc[T]
    def forward(self, flux, time, mask=None):
        B, T = flux.shape
        x = self.input_proj(flux.unsqueeze(-1)) + self.time_enc(time)
        if T >= self.detrend_ds * 2:
            x = self.detrend(x)
        kpm = ~mask if mask is not None else None
        x = self.norm(self.transformer(x, mask=self._cm(T, flux.device), src_key_padding_mask=kpm))
        return self.pred_head(x).squeeze(-1), torch.clamp(self.var_head(x).squeeze(-1), -10, 5)

wm = TransformerWorldModel(128, 8, 4, 512, 0.1, 8).to(device)
ck = torch.load(CHECKPOINT_DIR / 'best_scaleup.pt', map_location=device)
wm.load_state_dict(ck['model'])
wm.eval()
print(f'Model loaded (epoch {ck["epoch"]})')

# === Pure numpy transit injection (no batman, no C extensions) ===
def inject_transit(time, flux, depth_ppm, duration_hours=6.0):
    """Inject a realistic limb-darkened transit using pure numpy."""
    margin = (duration_hours / 24.0) * 3
    t0 = np.random.uniform(time.min() + margin, time.max() - margin)
    depth = depth_ppm / 1e6
    dur_days = duration_hours / 24.0
    half_dur = dur_days / 2.0
    ingress_frac = 0.15
    ingress_dur = half_dur * ingress_frac

    dt = np.abs(time - t0)
    transit = np.ones(len(time), dtype=np.float64)

    # Full transit (flat bottom)
    full = dt < (half_dur - ingress_dur)
    transit[full] = 1.0 - depth

    # Ingress/egress ramps
    ramp = (dt >= (half_dur - ingress_dur)) & (dt < half_dur)
    if ramp.any():
        frac = (half_dur - dt[ramp]) / ingress_dur
        transit[ramp] = 1.0 - depth * np.clip(frac, 0, 1)

    # Quadratic limb darkening (u1=0.3, u2=0.2)
    in_transit = dt < half_dur
    if in_transit.any():
        mu = np.sqrt(np.clip(1.0 - (dt[in_transit] / half_dur) ** 2, 0, 1))
        ld_factor = 1.0 - 0.3 * (1.0 - mu) - 0.2 * (1.0 - mu) ** 2
        ld_norm = 1.0 - 0.3 / 3.0 - 0.2 / 6.0
        correction = ld_factor / ld_norm
        old_transit = transit[in_transit].copy()
        transit[in_transit] = 1.0 - (1.0 - old_transit) * correction

    actual_depth = float((1.0 - transit.min()) * 1e6)
    return (flux * transit).astype(np.float32), t0, actual_depth

# === Matched filter helpers (inlined for data lab — no exomamba import needed) ===
def _box_template(n_points):
    """Zero-mean box transit template."""
    tmpl = np.zeros(n_points * 3)
    tmpl[n_points:n_points * 2] = -1.0
    tmpl -= tmpl.mean()
    return tmpl

def _rolling_mad(arr, window):
    """Rolling Median Absolute Deviation — robust noise estimator."""
    half_w = window // 2
    n = len(arr)
    if n < window:
        med = np.median(arr)
        return np.full(n, max(np.median(np.abs(arr - med)) * 1.4826, 1e-10))
    mad = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half_w), min(n, i + half_w + 1)
        seg = arr[lo:hi]
        mad[i] = np.median(np.abs(seg - np.median(seg)))
    mad *= 1.4826
    return np.maximum(mad, 1e-10)

def matched_filter_snr(residual, dur_points, transit_idx):
    """Matched filter SNR at a known transit location."""
    n = len(residual)
    test_durs = sorted(set(d for d in [max(2, dur_points // 2), dur_points,
                       min(n // 4, dur_points * 2)] if d * 3 < n))
    if not test_durs:
        test_durs = [dur_points]
    best_snr = 0.0
    for dur in test_durs:
        tmpl = _box_template(dur)
        conv = fftconvolve(residual, tmpl[::-1], mode='same')
        tmpl_e = np.sqrt(np.sum(tmpl ** 2))
        if tmpl_e > 0:
            conv /= tmpl_e
        noise_w = max(dur * 10, 100)
        local_noise = _rolling_mad(residual, noise_w) / np.sqrt(dur)
        snr_map = np.abs(conv) / np.maximum(local_noise * tmpl_e, 1e-10)
        snr_map = np.where(conv < 0, snr_map, 0)  # Only negative dips
        lo = max(0, transit_idx - dur)
        hi = min(n, transit_idx + dur + 1)
        s = float(np.max(snr_map[lo:hi])) if hi > lo else 0.0
        best_snr = max(best_snr, s)
    return best_snr

def variance_weighted_snr(residual, pred_var, dur_points, transit_idx):
    """Variance-weighted matched filter SNR."""
    safe_var = np.maximum(pred_var, 1e-10)
    weights = 1.0 / np.sqrt(safe_var)
    med_w = np.median(weights)
    if med_w > 0:
        weights /= med_w
    wr = residual * weights
    return matched_filter_snr(wr, dur_points, transit_idx)

# === World model detection (v2: matched filter + variance weighting) ===
def detect_transit(time_arr, flux_arr, transit_time, dur_hours):
    """Detect single transit using world model residuals + matched filtering."""
    T = len(flux_arr)
    pred_sum = np.zeros(T - 1, dtype=np.float64)
    var_sum = np.zeros(T - 1, dtype=np.float64)
    counts = np.zeros(T - 1, dtype=np.int32)

    wm.eval()
    with torch.no_grad():
        for start in range(0, T - WINDOW_SIZE + 1, STRIDE):
            f = torch.tensor(flux_arr[start:start + WINDOW_SIZE - 1]).unsqueeze(0).to(device)
            t = torch.tensor(time_arr[start:start + WINDOW_SIZE - 1]).unsqueeze(0).to(device)
            m = torch.ones_like(f, dtype=torch.bool)
            pred, log_var = wm(f, t, m)
            end = start + WINDOW_SIZE - 1
            pred_np = pred.cpu().numpy()[0]
            var_np = np.exp(log_var.cpu().numpy()[0])
            pred_sum[start:end - 1] += pred_np[:-1]
            var_sum[start:end - 1] += var_np[:-1]
            counts[start:end - 1] += 1
            del f, t, m, pred, log_var

    valid = counts > 0
    pred_sum[valid] /= counts[valid]
    var_sum[valid] /= counts[valid]

    actual = flux_arr[1:].astype(np.float64)
    time_out = time_arr[1:]
    residual = np.zeros_like(actual)
    residual[valid] = actual[valid] - pred_sum[valid]

    # Work on valid region only
    r = residual[valid]
    pv = var_sum[valid]
    tv = time_out[valid]

    dur_days = dur_hours / 24.0
    dur_points = max(2, int(dur_hours * 60 / 29.4))

    # In/out transit masks for simple method + depth estimate
    in_t = np.abs(tv - transit_time) < dur_days
    out_t = np.abs(tv - transit_time) >= dur_days

    if in_t.sum() == 0 or out_t.sum() < 10:
        del pred_sum, var_sum, counts, residual
        return False, 0.0, 0.0

    # Method 1: Simple median (backward compat baseline)
    mi = float(np.median(r[in_t]))
    mo = float(np.median(r[out_t]))
    so = float(np.std(r[out_t]))
    snr_simple = (mo - mi) / so if so > 0 else 0.0

    # Transit location index in valid array
    transit_idx = int(np.argmin(np.abs(tv - transit_time)))

    # Method 2: Matched filter
    snr_mf = matched_filter_snr(r, dur_points, transit_idx)

    # Method 3: Variance-weighted matched filter
    snr_vw = variance_weighted_snr(r, pv, dur_points, transit_idx)

    # Best across all methods
    snr_best = max(snr_simple, snr_mf, snr_vw)
    depth_ppm = float((mo - mi) * 1e6) if so > 0 else 0.0

    del pred_sum, var_sum, counts, residual
    return snr_best > DETECTION_THRESHOLD_SIGMA, float(snr_best), depth_ppm

# === RUN ===
print(f'\n=== DEPTH: {DEPTH} ppm ===')
results = []
det = 0

for i in range(len(host_lcs)):
    try:
        host = host_lcs[i]
        dur = float(np.random.choice(TEST_DURATIONS))
        mf, tc, ad = inject_transit(host['time'].copy(), host['flux'].copy(), DEPTH, dur)
        detected, snr, rd = detect_transit(host['time'], mf, tc, dur)
        results.append({'depth': DEPTH, 'detected': detected, 'snr': snr, 'res_depth': rd, 'dur': dur})
        if detected:
            det += 1
        del mf
        if i % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()
        if i % 25 == 0:
            print(f'  {i}/{len(host_lcs)} ({det} detected)')
    except Exception as e:
        print(f'  Error at {i}: {e}')
        continue

rate = det / max(len(host_lcs), 1) * 100
print(f'\nResult: {det}/{len(host_lcs)} detected ({rate:.1f}%)')

with open(RESULTS_DIR / f'depth_{DEPTH}.json', 'w') as f:
    json.dump({'depth': DEPTH, 'results': results, 'detected': det,
               'total': len(host_lcs), 'rate': rate}, f)
print(f'Saved: results_single_transit/depth_{DEPTH}.json')
