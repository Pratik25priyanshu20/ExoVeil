# ExoMamba Project Instructions

## What This Is
ExoMamba: World-model-based exoplanet transit detection with hybrid Mamba-Transformer architecture and decomposed uncertainty quantification. Research project targeting MNRAS/AJ publication and PhD application portfolio.

## Key Docs
- `docs/RESEARCH_PLAN.md` — Master plan (read first for context)
- `docs/ARCHITECTURE.md` — Technical design
- `docs/EXPERIMENTS.md` — Experimental protocols
- `docs/LITERATURE_REVIEW.md` — Literature review and gaps

## Tech Stack
- Python 3.10+
- PyTorch 2.x
- mamba-ssm (for Mamba layers)
- lightkurve (Kepler/TESS data access)
- astropy (astronomy utilities)
- numpy, pandas, h5py, scipy
- matplotlib, seaborn (visualization)

## Code Conventions
- Package: `exomamba/` with submodules (config, data, models, detection, uncertainty, evaluation, utils)
- Config: YAML files in `configs/` + Python dataclasses in `exomamba/config/`
- Scripts: `scripts/` for CLI entry points
- Notebooks: `notebooks/` — self-contained for data lab upload (include pip installs, downloads)
- Tests: `tests/` with pytest

## Running
- Local (macOS): development, editing, non-GPU work
- Data lab (Kaggle/Colab): GPU training via uploaded notebooks/scripts
- Notebooks must be self-contained: pip installs, data download, checkpointing, result saving

## Important
- Kepler DR25 TCEs are the primary benchmark dataset
- No star-level data leakage between train/val/test splits
- All experiments: 5 random seeds, Wilcoxon significance tests
- Reproducibility: deterministic mode, pinned seeds, config YAML for every run
