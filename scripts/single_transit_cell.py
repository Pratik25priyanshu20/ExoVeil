"""Single-transit injection+detection cell. Copy-paste into notebook after loading imports, hosts, and world model."""

# === CONFIG ===
STRIDE = 256  # THE FIX — was 64, caused kernel crash
TEST_DEPTHS = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
TEST_DURATIONS = [3.0, 6.0, 9.0, 12.0]
DETECTION_THRESHOLD_SIGMA = 3.0
RESULTS_DIR = Path('results_single_transit')
RESULTS_DIR.mkdir(exist_ok=True)


def inject_single_transit(time, flux, depth_ppm, duration_hours=6.0, impact=0.3):
    margin = (duration_hours / 24.0) * 2
    transit_time = np.random.uniform(time.min() + margin, time.max() - margin)
    rp_rs = np.sqrt(depth_ppm / 1e6)
    params = batman.TransitParams()
    params.t0 = transit_time
    params.per = 1000.0
    params.rp = rp_rs
    params.a = 50.0
    params.inc = min(np.degrees(np.arccos(impact * params.a / (1 + rp_rs))), 90.0)
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = 'quadratic'
    params.u = [0.3, 0.2]
    m = batman.TransitModel(params, time)
    transit_flux = m.light_curve(params)
    actual_depth = float((1.0 - transit_flux.min()) * 1e6)
    result = (flux * transit_flux).astype(np.float32)
    del m, transit_flux
    return result, transit_time, actual_depth


def detect_single_transit(time_arr, flux_arr, transit_time, transit_dur_hours):
    T = len(flux_arr)
    pred_all = np.zeros(T - 1, dtype=np.float32)
    counts = np.zeros(T - 1, dtype=np.int16)

    wm.eval()
    with torch.no_grad():
        for start in range(0, T - WINDOW_SIZE + 1, STRIDE):
            f = torch.tensor(flux_arr[start:start + WINDOW_SIZE - 1]).unsqueeze(0).to(device)
            t = torch.tensor(time_arr[start:start + WINDOW_SIZE - 1]).unsqueeze(0).to(device)
            m = torch.ones_like(f, dtype=torch.bool)
            pred, _ = wm(f, t, m)
            end = start + WINDOW_SIZE - 1
            pred_all[start:end - 1] += pred.cpu().numpy()[0][:-1]
            counts[start:end - 1] += 1
            del f, t, m, pred

    valid = counts > 0
    pred_all[valid] /= counts[valid]
    residual = flux_arr[1:] - pred_all
    time_out = time_arr[1:]
    dur_days = transit_dur_hours / 24.0

    in_t = (np.abs(time_out - transit_time) < dur_days) & valid
    out_t = (np.abs(time_out - transit_time) >= dur_days) & valid

    if in_t.sum() == 0 or out_t.sum() < 10:
        del pred_all, counts, residual
        return False, 0.0, 0.0

    mean_in = float(np.median(residual[in_t]))
    mean_out = float(np.median(residual[out_t]))
    std_out = float(np.std(residual[out_t]))

    del pred_all, counts, residual

    if std_out == 0:
        return False, 0.0, 0.0

    snr = (mean_out - mean_in) / std_out
    detected = snr > DETECTION_THRESHOLD_SIGMA
    return detected, float(snr), float((mean_out - mean_in) * 1e6)


# === RUN WITH CHECKPOINTING ===
checkpoint_file = RESULTS_DIR / 'checkpoint.pkl'

if checkpoint_file.exists():
    with open(checkpoint_file, 'rb') as f:
        saved = pickle.load(f)
    results = saved['results']
    completed = saved['completed']
    print(f'Resumed. Done: {completed}')
else:
    results = []
    completed = []

for depth in TEST_DEPTHS:
    if depth in completed:
        print(f'Skip {depth} ppm (done)')
        continue

    print(f'\n--- {depth} ppm ---')
    det_count = 0

    for i in tqdm(range(len(host_lcs)), desc=f'{depth}ppm', leave=False):
        try:
            host = host_lcs[i]
            dur = float(np.random.choice(TEST_DURATIONS))
            imp = float(np.random.uniform(0.0, 0.7))

            mod_flux, tc, ad = inject_single_transit(
                host['time'].copy(), host['flux'].copy(), depth, dur, imp
            )

            detected, snr, rd = detect_single_transit(host['time'], mod_flux, tc, dur)

            results.append({
                'depth': depth, 'detected': detected,
                'snr': snr, 'res_depth': rd, 'dur': dur,
            })

            if detected:
                det_count += 1

            del mod_flux
            if i % 5 == 0:
                torch.cuda.empty_cache()
                gc.collect()

        except Exception:
            continue

    completed.append(depth)
    rate = det_count / len(host_lcs) * 100
    print(f'  {det_count}/{len(host_lcs)} ({rate:.1f}%)')

    with open(checkpoint_file, 'wb') as f:
        pickle.dump({'results': results, 'completed': completed}, f)

    torch.cuda.empty_cache()
    gc.collect()

results_df = pd.DataFrame(results)
print(f'\nDone: {len(results_df)} tests, {results_df["detected"].sum()} detected ({results_df["detected"].mean()*100:.1f}%)')
