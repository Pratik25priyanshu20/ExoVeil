"""Download light curves from MAST (Kepler + TESS). No lightkurve needed."""

import re
import io
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits


def download_kepler(kepid, cache_dir=None):
    """Download a Kepler light curve directly from MAST.

    Args:
        kepid: Kepler Input Catalog ID (integer).
        cache_dir: Directory to cache .npz files. If None, returns arrays directly.

    Returns:
        Dict with 'time', 'flux', 'flux_err' arrays.
    """
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f'kic_{kepid}.npz'
        if cached.exists():
            d = np.load(cached)
            return {'time': d['time'], 'flux': d['flux'], 'flux_err': d['flux_err']}

    padded = str(kepid).zfill(9)
    base_url = f"https://archive.stsci.edu/missions/kepler/lightcurves/{padded[:4]}/{padded}/"

    resp = requests.get(base_url, timeout=30)
    if resp.status_code != 200:
        raise ValueError(f"Star KIC {kepid} not found on MAST")

    fits_files = sorted(set(re.findall(r'(kplr\d+[-_]\w+_llc\.fits)', resp.text)))
    if not fits_files:
        raise ValueError(f"No light curve files found for KIC {kepid}")

    all_t, all_f, all_fe = [], [], []
    for fname in fits_files:
        r = requests.get(base_url + fname, timeout=60)
        if r.status_code != 200:
            continue
        with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
            d = hdul[1].data
            t = d['TIME'].astype(np.float64)
            f = d['PDCSAP_FLUX'].astype(np.float64)
            fe = d['PDCSAP_FLUX_ERR'].astype(np.float64)
            v = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
            if v.sum() > 0:
                med = np.median(f[v])
                if med > 0:
                    all_t.append(t[v])
                    all_f.append(f[v] / med)
                    all_fe.append(fe[v] / med)

    if not all_t:
        raise ValueError(f"No valid data for KIC {kepid}")

    time = np.concatenate(all_t)
    flux = np.concatenate(all_f)
    flux_err = np.concatenate(all_fe)
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    if cache_dir:
        np.savez_compressed(cached, time=time, flux=flux, flux_err=flux_err)

    return {'time': time, 'flux': flux, 'flux_err': flux_err}


def download_tess(tic_id, cache_dir=None):
    """Download a TESS light curve directly from MAST.

    Args:
        tic_id: TESS Input Catalog ID (integer).
        cache_dir: Directory to cache .npz files.

    Returns:
        Dict with 'time', 'flux', 'flux_err' arrays.
    """
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f'tic_{tic_id}.npz'
        if cached.exists():
            d = np.load(cached)
            return {'time': d['time'], 'flux': d['flux'], 'flux_err': d['flux_err']}

    padded = str(tic_id).zfill(16)
    t1, t2, t3, t4 = padded[:4], padded[4:8], padded[8:12], padded[12:16]

    all_t, all_f, all_fe = [], [], []
    for sector in range(1, 80):
        s = f'{sector:04d}'
        url = f'https://archive.stsci.edu/missions/tess/tid/s{s}/{t1}/{t2}/{t3}/{t4}/'
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            continue
        fits_files = re.findall(r'(tess\S+_lc\.fits)', resp.text)
        for fname in set(fits_files):
            r = requests.get(url + fname, timeout=60)
            if r.status_code != 200:
                continue
            with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
                d = hdul[1].data
                t = d['TIME'].astype(np.float64)
                f = d['PDCSAP_FLUX'].astype(np.float64)
                fe = d['PDCSAP_FLUX_ERR'].astype(np.float64)
                v = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (f > 0)
                if v.sum() > 10:
                    med = np.median(f[v])
                    if med > 0:
                        all_t.append(t[v])
                        all_f.append(f[v] / med)
                        all_fe.append(fe[v] / med)

    if not all_t:
        raise ValueError(f"No TESS data found for TIC {tic_id}")

    time = np.concatenate(all_t)
    flux = np.concatenate(all_f)
    flux_err = np.concatenate(all_fe)
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    if cache_dir:
        np.savez_compressed(cached, time=time, flux=flux, flux_err=flux_err)

    return {'time': time, 'flux': flux, 'flux_err': flux_err}
