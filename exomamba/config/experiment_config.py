"""Experiment and data configuration."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data pipeline."""
    # Paths
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")

    # Kepler DR25
    kepler_tce_table: str = "q1_q17_dr25_tce"
    kepler_koi_table: str = "cumulative"

    # Preprocessing
    flux_column: str = "pdcsap_flux"
    quality_bitmask: str = "default"

    # Phase-folding
    global_view_bins: int = 2001
    local_view_bins: int = 201
    local_view_duration_factor: float = 2.0  # times transit duration

    # Splits
    train_fraction: float = 0.6
    val_fraction: float = 0.2
    test_fraction: float = 0.2

    # World model input
    max_sequence_length: int = 65536  # for unfolded light curves
    normalize_method: str = "median"  # "median" or "std"

    def __post_init__(self):
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.cache_dir = self.data_dir / "cache"


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    # Experiment identity
    name: str = "default"
    description: str = ""

    # Data
    data: DataConfig = field(default_factory=DataConfig)

    # Evaluation
    n_seeds: int = 5
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])

    # Output
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")
    log_dir: Path = Path("logs")

    # Flags
    deterministic: bool = True
    save_predictions: bool = True
    save_model: bool = True
