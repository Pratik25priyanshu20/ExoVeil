"""Batch download Kepler light curves with parallel workers and resume.

Downloads up to 5000 labeled Kepler TCE light curves:
- All ~2,643 confirmed planets
- ~2,357 random false positives (balanced dataset)

Usage:
    python scripts/batch_download.py                    # Download 5000
    python scripts/batch_download.py --max_total 2000   # Download 2000
    python scripts/batch_download.py --workers 8        # 8 parallel downloads
    python scripts/batch_download.py --resume            # Resume from checkpoint
"""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("batch_download")

PROJECT_ROOT = Path(__file__).parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LC_DIR = RAW_DIR / "light_curves"
CHECKPOINT_FILE = RAW_DIR / "download_progress.json"


def load_tce_table() -> pd.DataFrame:
    """Load the Kepler DR25 TCE table with labels."""
    tce_path = RAW_DIR / "kepler_dr25_tce.csv"
    koi_path = RAW_DIR / "kepler_koi_cumulative.csv"

    if not tce_path.exists() or not koi_path.exists():
        logger.info("Downloading TCE and KOI tables from NASA...")
        from exomamba.data.download import download_kepler_tce_table, download_koi_table
        download_kepler_tce_table(RAW_DIR)
        download_koi_table(RAW_DIR)

    tce_df = pd.read_csv(tce_path)
    koi_df = pd.read_csv(koi_path)

    # Label using KOI dispositions
    koi_lookup = {}
    for _, row in koi_df.iterrows():
        kepid = row["kepid"]
        disp = row.get("koi_disposition", "")
        if disp == "CONFIRMED":
            koi_lookup[kepid] = 1
        elif disp == "FALSE POSITIVE" and kepid not in koi_lookup:
            koi_lookup[kepid] = 0

    tce_df["label"] = tce_df["kepid"].map(koi_lookup).fillna(-1).astype(int)
    return tce_df


def select_targets(tce_df: pd.DataFrame, max_total: int = 5000, seed: int = 42) -> list[int]:
    """Select balanced set of planet + FP stars to download."""
    rng = np.random.RandomState(seed)

    planets = tce_df[tce_df["label"] == 1]["kepid"].unique()
    fps = tce_df[tce_df["label"] == 0]["kepid"].unique()

    logger.info(f"Available: {len(planets)} planet stars, {len(fps)} FP stars")

    # Take all planets, then balance with FPs
    n_planets = min(len(planets), max_total // 2)
    n_fps = min(len(fps), max_total - n_planets)

    selected_planets = rng.choice(planets, size=n_planets, replace=False)
    selected_fps = rng.choice(fps, size=n_fps, replace=False)

    targets = list(selected_planets) + list(selected_fps)
    rng.shuffle(targets)

    logger.info(f"Selected: {n_planets} planet stars + {n_fps} FP stars = {len(targets)} total")
    return [int(k) for k in targets]


def download_one(kepid: int) -> dict:
    """Download a single light curve. Returns status dict."""
    save_path = LC_DIR / f"kic_{kepid}.npz"

    if save_path.exists():
        return {"kepid": kepid, "status": "cached", "path": str(save_path)}

    try:
        import lightkurve as lk

        search = lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", cadence="long")
        if len(search) == 0:
            return {"kepid": kepid, "status": "not_found"}

        lc = search.download_all().stitch()
        t = lc.time.value.astype(np.float64)
        f = lc.flux.value.astype(np.float64)
        fe = lc.flux_err.value.astype(np.float64)

        valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
        if valid.sum() < 100:
            return {"kepid": kepid, "status": "too_short", "n_points": int(valid.sum())}

        np.savez_compressed(save_path, time=t[valid], flux=f[valid], flux_err=fe[valid])
        return {"kepid": kepid, "status": "downloaded", "n_points": int(valid.sum()),
                "path": str(save_path)}

    except Exception as e:
        return {"kepid": kepid, "status": "failed", "error": str(e)[:200]}


def save_checkpoint(completed: list[dict], remaining: list[int]):
    """Save progress for resume."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({
            "completed": completed,
            "remaining": remaining,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)


def load_checkpoint() -> tuple[list[dict], list[int]]:
    """Load progress from checkpoint."""
    if not CHECKPOINT_FILE.exists():
        return [], []
    with open(CHECKPOINT_FILE) as f:
        data = json.load(f)
    return data.get("completed", []), data.get("remaining", [])


def run_download(targets: list[int], max_workers: int = 6, batch_size: int = 50):
    """Download light curves with parallel workers and checkpointing."""
    LC_DIR.mkdir(parents=True, exist_ok=True)

    total = len(targets)
    completed_results = []
    stats = {"downloaded": 0, "cached": 0, "failed": 0, "not_found": 0, "too_short": 0}

    t0 = time.time()

    # Process in batches for checkpointing
    for batch_start in range(0, total, batch_size):
        batch = targets[batch_start:batch_start + batch_size]
        batch_results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(download_one, kid): kid for kid in batch}

            for future in as_completed(futures):
                result = future.result()
                batch_results.append(result)
                stats[result["status"]] = stats.get(result["status"], 0) + 1

                done = batch_start + len(batch_results)
                elapsed = time.time() - t0
                rate = done / elapsed * 3600 if elapsed > 0 else 0

                if done % 10 == 0 or done == total:
                    logger.info(
                        f"[{done}/{total}] "
                        f"DL:{stats['downloaded']} "
                        f"Cache:{stats['cached']} "
                        f"Fail:{stats['failed']} "
                        f"({rate:.0f}/hr)"
                    )

        completed_results.extend(batch_results)
        remaining = targets[batch_start + len(batch):]
        save_checkpoint(completed_results, remaining)

    elapsed = time.time() - t0
    logger.info(f"\nDone in {elapsed / 60:.1f} min")
    logger.info(f"Downloaded: {stats['downloaded']}, Cached: {stats['cached']}, "
                f"Failed: {stats['failed']}, Not found: {stats['not_found']}, "
                f"Too short: {stats['too_short']}")

    return completed_results


def main():
    parser = argparse.ArgumentParser(description="Batch download Kepler light curves")
    parser.add_argument("--max_total", type=int, default=5000, help="Max stars to download")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download workers")
    parser.add_argument("--batch_size", type=int, default=50, help="Checkpoint every N downloads")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("EXOVEIL Batch Light Curve Download")
    logger.info("=" * 60)

    if args.resume:
        completed, remaining = load_checkpoint()
        if remaining:
            logger.info(f"Resuming: {len(completed)} done, {len(remaining)} remaining")
            run_download(remaining, max_workers=args.workers, batch_size=args.batch_size)
            return
        else:
            logger.info("No remaining downloads in checkpoint. Starting fresh.")

    tce_df = load_tce_table()
    targets = select_targets(tce_df, max_total=args.max_total, seed=args.seed)

    # Skip already-downloaded
    existing = {int(p.stem.split("_")[1]) for p in LC_DIR.glob("kic_*.npz")}
    new_targets = [k for k in targets if k not in existing]
    cached = len(targets) - len(new_targets)

    logger.info(f"Already cached: {cached}, New to download: {len(new_targets)}")
    logger.info(f"Estimated time: {len(new_targets) * 45 / args.workers / 3600:.1f} hours "
                f"with {args.workers} workers")

    if new_targets:
        run_download(targets, max_workers=args.workers, batch_size=args.batch_size)
    else:
        logger.info("All targets already downloaded!")

    # Summary
    total_lcs = len(list(LC_DIR.glob("kic_*.npz")))
    logger.info(f"\nTotal light curves on disk: {total_lcs}")


if __name__ == "__main__":
    main()
