"""Phase 1: Download Kepler DR25 data, preprocess, create splits, sanity check.

Run locally (CPU only):
    python scripts/01_download_and_preprocess.py

This script:
1. Downloads Kepler DR25 TCE table from NASA Exoplanet Archive
2. Downloads sample light curves via lightkurve
3. Preprocesses: quality masking, detrending, normalization
4. Creates phase-folded views (global + local)
5. Creates train/val/test splits (no star leakage)
6. Saves dataset statistics and example plots
7. Runs a quick CNN sanity check
"""

import logging
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("exomamba")

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VIEWS_DIR = PROCESSED_DIR / "views"
LC_DIR = RAW_DIR / "light_curves"
FIGURES_DIR = PROJECT_ROOT / "figures"

SAMPLE_SIZE_PER_CLASS = 50  # For prototyping. Set higher for full run.

NASA_ARCHIVE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

TCE_COLUMNS = [
    "kepid", "tce_plnt_num", "tce_period", "tce_time0bk",
    "tce_duration", "tce_depth", "tce_prad", "tce_impact",
    "tce_steff", "tce_slogg", "tce_sradius", "tce_model_snr",
]


def setup_dirs():
    for d in [RAW_DIR, PROCESSED_DIR, VIEWS_DIR, LC_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Step 1: Download TCE table
# ──────────────────────────────────────────────
def download_tce_table() -> pd.DataFrame:
    save_path = RAW_DIR / "kepler_dr25_tce.csv"

    if save_path.exists():
        logger.info(f"Loading cached TCE table from {save_path}")
        return pd.read_csv(save_path)

    logger.info("Downloading Kepler DR25 TCE table from NASA Exoplanet Archive...")
    columns_str = ",".join(TCE_COLUMNS)
    query = f"SELECT {columns_str} FROM q1_q17_dr25_tce"
    params = {"query": query, "format": "csv"}
    url = f"{NASA_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
    urllib.request.urlretrieve(url, save_path)

    df = pd.read_csv(save_path)
    logger.info(f"Downloaded {len(df)} TCEs")
    return df


def download_koi_table() -> pd.DataFrame:
    """Download KOI cumulative table for dispositions (CONFIRMED / FALSE POSITIVE)."""
    save_path = RAW_DIR / "kepler_koi_cumulative.csv"

    if save_path.exists():
        logger.info(f"Loading cached KOI table from {save_path}")
        return pd.read_csv(save_path)

    logger.info("Downloading KOI cumulative table...")
    query = "SELECT kepid,koi_disposition,koi_pdisposition,koi_period,koi_time0bk,koi_depth,koi_duration FROM cumulative"
    params = {"query": query, "format": "csv"}
    url = f"{NASA_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
    urllib.request.urlretrieve(url, save_path)

    df = pd.read_csv(save_path)
    logger.info(f"Downloaded {len(df)} KOIs")
    return df


def create_labels(tce_df: pd.DataFrame, koi_df: pd.DataFrame) -> pd.DataFrame:
    """Merge TCE table with KOI dispositions to create labels."""
    df = tce_df.copy()

    # Create a lookup: kepid → disposition from KOI table
    # Use the most definitive disposition per star
    koi_lookup = {}
    for _, row in koi_df.iterrows():
        kepid = row["kepid"]
        disp = row["koi_disposition"]
        if disp == "CONFIRMED":
            koi_lookup[kepid] = 1
        elif disp == "FALSE POSITIVE" and kepid not in koi_lookup:
            koi_lookup[kepid] = 0
        elif disp == "CANDIDATE" and kepid not in koi_lookup:
            koi_lookup[kepid] = -1

    df["label"] = df["kepid"].map(koi_lookup).fillna(-1).astype(int)

    n_planet = (df["label"] == 1).sum()
    n_fp = (df["label"] == 0).sum()
    n_unlabeled = (df["label"] == -1).sum()

    logger.info(f"Planets: {n_planet}, False Positives: {n_fp}, Unlabeled: {n_unlabeled}")
    if n_planet > 0:
        logger.info(f"Class imbalance (FP:Planet): {n_fp / n_planet:.1f}:1")

    return df


# ──────────────────────────────────────────────
# Step 2: Download light curves
# ──────────────────────────────────────────────
def download_sample_light_curves(tce_df: pd.DataFrame) -> list[int]:
    import lightkurve as lk

    labeled = tce_df[tce_df["label"] != -1]
    planets = labeled[labeled["label"] == 1].sample(SAMPLE_SIZE_PER_CLASS, random_state=42)
    fps = labeled[labeled["label"] == 0].sample(SAMPLE_SIZE_PER_CLASS, random_state=42)
    sample = pd.concat([planets, fps]).reset_index(drop=True)

    logger.info(f"Downloading {len(sample)} light curves ({SAMPLE_SIZE_PER_CLASS} per class)...")

    downloaded = []
    failed = []

    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Downloading LCs"):
        kepid = int(row["kepid"])
        save_path = LC_DIR / f"kic_{kepid}.npz"

        if save_path.exists():
            downloaded.append(kepid)
            continue

        try:
            search = lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", cadence="long")
            if len(search) == 0:
                failed.append(kepid)
                continue

            lc = search.download_all().stitch()
            time = lc.time.value.astype(np.float64)
            flux = lc.flux.value.astype(np.float64)
            flux_err = lc.flux_err.value.astype(np.float64)

            valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err)
            np.savez_compressed(save_path, time=time[valid], flux=flux[valid], flux_err=flux_err[valid])
            downloaded.append(kepid)

        except Exception as e:
            failed.append(kepid)
            logger.warning(f"Failed KIC {kepid}: {e}")

    logger.info(f"Downloaded: {len(downloaded)}/{len(sample)}, Failed: {len(failed)}")
    return sample


# ──────────────────────────────────────────────
# Step 3: Preprocess & phase-fold
# ──────────────────────────────────────────────
def preprocess_flux(time, flux, window_hours=48.0, sigma_clip=5.0):
    for _ in range(3):
        median = np.median(flux)
        std = np.std(flux)
        if std == 0:
            break
        mask = np.abs(flux - median) < sigma_clip * std
        time, flux = time[mask], flux[mask]

    window = int(window_hours * 60 / 29.4)
    window = window if window % 2 == 1 else window + 1
    window = min(window, len(flux))
    window = window if window % 2 == 1 else window - 1

    if window >= 5:
        trend = savgol_filter(flux, window, 2)
        trend[trend == 0] = np.median(flux)
        flux = flux / trend
    else:
        median = np.median(flux)
        flux = flux / median if median != 0 else flux

    return time, flux


def phase_fold_and_bin(time, flux, period, epoch, duration, global_bins=2001, local_bins=201):
    phase = ((time - epoch) % period) / period
    phase[phase > 0.5] -= 1.0

    # Global view
    bin_edges = np.linspace(-0.5, 0.5, global_bins + 1)
    global_view = np.ones(global_bins)
    for i in range(global_bins):
        mask = (phase >= bin_edges[i]) & (phase < bin_edges[i + 1])
        if mask.sum() > 0:
            global_view[i] = np.median(flux[mask])

    # Local view
    dur_phase = (duration / 24.0) / period
    half_w = min(2.0 * dur_phase, 0.5)
    if half_w <= 0:
        half_w = 0.05

    bin_edges_local = np.linspace(-half_w, half_w, local_bins + 1)
    local_view = np.ones(local_bins)
    for i in range(local_bins):
        mask = (phase >= bin_edges_local[i]) & (phase < bin_edges_local[i + 1])
        if mask.sum() > 0:
            local_view[i] = np.median(flux[mask])

    return global_view, local_view


def process_all(sample_df: pd.DataFrame) -> pd.DataFrame:
    processed = []

    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Processing"):
        kepid = int(row["kepid"])
        tce_num = int(row["tce_plnt_num"])
        lc_path = LC_DIR / f"kic_{kepid}.npz"

        if not lc_path.exists():
            continue

        data = np.load(lc_path)
        time_p, flux_p = preprocess_flux(data["time"], data["flux"])

        if len(time_p) < 100:
            continue

        period = row["tce_period"]
        epoch = row["tce_time0bk"]
        duration = row["tce_duration"]

        if any(np.isnan(v) for v in [period, epoch, duration]):
            continue
        if period <= 0 or duration <= 0:
            continue

        global_view, local_view = phase_fold_and_bin(time_p, flux_p, period, epoch, duration)

        view_path = VIEWS_DIR / f"kic_{kepid}_tce_{tce_num}.npz"
        np.savez_compressed(view_path, global_view=global_view, local_view=local_view)

        processed.append({
            "kepid": kepid,
            "tce_plnt_num": tce_num,
            "label": int(row["label"]),
            "period": period,
            "depth": row["tce_depth"],
            "duration": duration,
            "snr": row["tce_model_snr"],
        })

    df = pd.DataFrame(processed)
    logger.info(f"Processed {len(df)} TCEs: {(df['label']==1).sum()} planets, {(df['label']==0).sum()} FPs")
    return df


# ──────────────────────────────────────────────
# Step 4: Create splits
# ──────────────────────────────────────────────
def create_splits(processed_df: pd.DataFrame):
    unique_stars = processed_df["kepid"].unique()
    rng = np.random.RandomState(42)
    rng.shuffle(unique_stars)

    n = len(unique_stars)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)

    train_stars = set(unique_stars[:n_train])
    val_stars = set(unique_stars[n_train:n_train + n_val])
    test_stars = set(unique_stars[n_train + n_val:])

    train_df = processed_df[processed_df["kepid"].isin(train_stars)].reset_index(drop=True)
    val_df = processed_df[processed_df["kepid"].isin(val_stars)].reset_index(drop=True)
    test_df = processed_df[processed_df["kepid"].isin(test_stars)].reset_index(drop=True)

    train_df.to_csv(PROCESSED_DIR / "train_index.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val_index.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_index.csv", index=False)

    logger.info(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    assert len(train_stars & val_stars) == 0, "Star leakage!"
    assert len(train_stars & test_stars) == 0, "Star leakage!"
    logger.info("No star leakage confirmed.")

    return train_df, val_df, test_df


# ──────────────────────────────────────────────
# Step 5: Visualize
# ──────────────────────────────────────────────
def plot_examples(processed_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    for col, label_val, label_name in [(0, 1, "Planet"), (1, 0, "False Positive")]:
        subset = processed_df[processed_df["label"] == label_val]
        if len(subset) == 0:
            continue

        example = subset.iloc[0]
        view_path = VIEWS_DIR / f"kic_{int(example['kepid'])}_tce_{int(example['tce_plnt_num'])}.npz"
        data = np.load(view_path)

        axes[0, col].plot(data["global_view"], "k-", linewidth=0.5)
        axes[0, col].set_title(f"{label_name} — Global View (KIC {int(example['kepid'])})")
        axes[0, col].set_xlabel("Phase bin")
        axes[0, col].set_ylabel("Normalized flux")

        axes[1, col].plot(data["local_view"], "b-", linewidth=1.0)
        axes[1, col].set_title(f"{label_name} — Local View")
        axes[1, col].set_xlabel("Phase bin (zoomed)")
        axes[1, col].set_ylabel("Normalized flux")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "example_views.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {FIGURES_DIR / 'example_views.png'}")


def plot_dataset_stats(tce_df: pd.DataFrame):
    labeled = tce_df[tce_df["label"] != -1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for label, name, color in [(1, "Planet", "blue"), (0, "FP", "red")]:
        s = labeled[labeled["label"] == label]
        axes[0].hist(np.log10(s["tce_depth"].clip(1)), bins=50, alpha=0.5, label=name, color=color)
        axes[1].hist(np.log10(s["tce_period"].clip(0.1)), bins=50, alpha=0.5, label=name, color=color)
        axes[2].hist(np.log10(s["tce_model_snr"].clip(1)), bins=50, alpha=0.5, label=name, color=color)

    axes[0].set_xlabel("log10(Depth / ppm)")
    axes[0].set_title("Transit Depth")
    axes[0].legend()
    axes[1].set_xlabel("log10(Period / days)")
    axes[1].set_title("Orbital Period")
    axes[1].legend()
    axes[2].set_xlabel("log10(SNR)")
    axes[2].set_title("Transit SNR")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dataset_statistics.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {FIGURES_DIR / 'dataset_statistics.png'}")


# ──────────────────────────────────────────────
# Step 6: Sanity check CNN
# ──────────────────────────────────────────────
def run_sanity_check(train_df, val_df):
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, roc_auc_score
    from torch.utils.data import DataLoader, Dataset

    class SimpleDS(Dataset):
        def __init__(self, df):
            self.df = df.reset_index(drop=True)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            path = VIEWS_DIR / f"kic_{int(row['kepid'])}_tce_{int(row['tce_plnt_num'])}.npz"
            data = np.load(path)
            return {
                "global_view": torch.tensor(data["global_view"], dtype=torch.float32),
                "local_view": torch.tensor(data["local_view"], dtype=torch.float32),
                "label": torch.tensor(int(row["label"]), dtype=torch.float32),
            }

    class QuickCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(5),
                nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(5),
                nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
            )
            self.l = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(3),
                nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
            )
            self.fc = nn.Sequential(
                nn.Linear(64 * 8 + 32 * 8, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 1),
            )

        def forward(self, gv, lv):
            g = self.g(gv.unsqueeze(1)).flatten(1)
            l = self.l(lv.unsqueeze(1)).flatten(1)
            return self.fc(torch.cat([g, l], dim=1))

    train_loader = DataLoader(SimpleDS(train_df), batch_size=32, shuffle=True)
    val_loader = DataLoader(SimpleDS(val_df), batch_size=32)

    device = torch.device("cpu")
    model = QuickCNN().to(device)

    n_pos = (train_df["label"] == 1).sum()
    n_neg = (train_df["label"] == 0).sum()
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    logger.info(f"CNN params: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(20):
        model.train()
        total_loss = 0
        for batch in train_loader:
            logits = model(batch["global_view"], batch["local_view"]).squeeze()
            loss = criterion(logits, batch["label"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["global_view"], batch["local_view"]).squeeze()
                preds.extend(torch.sigmoid(logits).numpy())
                labels.extend(batch["label"].numpy())

        preds, labels = np.array(preds), np.array(labels)
        if len(np.unique(labels)) > 1:
            auc = roc_auc_score(labels, preds)
            f1 = f1_score(labels, (preds >= 0.5).astype(int))
            logger.info(f"Epoch {epoch + 1:2d}/20 | Loss: {total_loss / len(train_loader):.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

    if len(np.unique(labels)) > 1:
        final_auc = roc_auc_score(labels, preds)
        logger.info(f"\nSanity check {'PASSED' if final_auc > 0.5 else 'FAILED'} — AUC: {final_auc:.4f}")
    else:
        logger.warning("Single class in validation set — cannot compute AUC")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("ExoMamba Phase 1: Data Pipeline")
    logger.info("=" * 60)

    setup_dirs()

    # Step 1
    logger.info("\n--- Step 1: Download TCE + KOI tables ---")
    tce_df = download_tce_table()
    koi_df = download_koi_table()
    tce_df = create_labels(tce_df, koi_df)

    # Step 2
    logger.info("\n--- Step 2: Download sample light curves ---")
    sample_df = download_sample_light_curves(tce_df)

    # Step 3
    logger.info("\n--- Step 3: Preprocess & phase-fold ---")
    processed_df = process_all(sample_df)

    if len(processed_df) == 0:
        logger.error("No TCEs processed! Check data download.")
        sys.exit(1)

    # Step 4
    logger.info("\n--- Step 4: Create splits ---")
    train_df, val_df, test_df = create_splits(processed_df)

    # Step 5
    logger.info("\n--- Step 5: Visualize ---")
    plot_examples(processed_df)
    plot_dataset_stats(tce_df)

    # Step 6
    logger.info("\n--- Step 6: Sanity check CNN ---")
    if len(train_df) > 5 and len(val_df) > 5:
        run_sanity_check(train_df, val_df)
    else:
        logger.warning("Too few samples for sanity check CNN")

    logger.info("\n" + "=" * 60)
    logger.info("Phase 1 complete!")
    logger.info(f"  TCE table: {RAW_DIR / 'kepler_dr25_tce.csv'}")
    logger.info(f"  Light curves: {LC_DIR}")
    logger.info(f"  Processed views: {VIEWS_DIR}")
    logger.info(f"  Splits: {PROCESSED_DIR / 'train_index.csv'}")
    logger.info("Next: Phase 2 — Build the world model")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
