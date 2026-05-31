# EXOVEIL: Technical Architecture Document

**Project:** EXOVEIL  
**Last Updated:** 2026-05-21  
**Status:** Design Phase

---

## 1. System Overview

EXOVEIL is a world-model-based exoplanet transit detection system. Instead of classifying light curves as "planet / not planet," it learns to predict a star's expected photometric behavior and detects transits as prediction anomalies.

```
┌─────────────────────────────────────────────────────────────┐
│                    EXOVEIL Pipeline                         │
│                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐  │
│  │   Data    │──▶│  World   │──▶│ Anomaly  │──▶│   UQ   │  │
│  │ Pipeline  │   │  Model   │   │ Detector │   │ Layer  │  │
│  └──────────┘   └──────────┘   └──────────┘   └────────┘  │
│       │              │              │              │         │
│       ▼              ▼              ▼              ▼         │
│  Preprocessed   Predicted      Residuals &    Confidence    │
│  Light Curves   Flux Values    Transit Scores  + Uncertainty│
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Data Pipeline

### 2.1 Data Sources

```
NASA Exoplanet Archive ──▶ TCE labels (planet/FP disposition)
         │
MAST Archive ────────────▶ Kepler/TESS light curves (FITS files)
         │
Lightkurve ──────────────▶ Python API for download + preprocessing
```

### 2.2 Preprocessing Pipeline

```
Raw FITS file
    │
    ▼
[1] Extract PDCSAP flux (Pre-search Data Conditioning)
    │
    ▼
[2] Quality flag masking (remove thruster firings, cosmic rays, etc.)
    │
    ▼
[3] NaN/Inf removal and interpolation
    │
    ▼
[4] Normalization (median-normalize to 1.0)
    │
    ▼
[5] Split into two representations:
    │
    ├──▶ Phase-folded view (for benchmark comparison)
    │    - Fold at known/candidate period
    │    - Bin to 2,001 points (global) + 201 points (local)
    │    - Standard for AstroNet/ExoMiner comparison
    │
    └──▶ Unfolded view (for world model + single-transit detection)
         - Full time series (~65K points for Kepler, variable for TESS)
         - Preserve timestamps (for irregular sampling handling)
         - Preserve data gaps (no interpolation across large gaps)
```

### 2.3 Data Splits

Following ExoMiner's protocol for fair comparison:

| Split | Purpose | Size |
|-------|---------|------|
| Train | Model training | 60% of TCEs (~18.5K) |
| Validation | Hyperparameter tuning, threshold optimization | 20% (~6.2K) |
| Test | Final evaluation (never touched during development) | 20% (~6.2K) |

- Stratified splits preserving class ratios
- No star-level leakage: all TCEs from the same star in the same split
- 5 random seeds for statistical significance

---

## 3. World Model Architecture

### 3.1 Overview

The world model is a sequence-to-sequence model trained to predict the next flux value(s) given the history. It learns what a star "should" look like — its normal variability patterns, systematic trends, and noise characteristics.

### 3.2 Hybrid Mamba-Transformer Design

```
Input: x = [x_1, x_2, ..., x_T]  (flux values with timestamps)
       t = [t_1, t_2, ..., t_T]  (timestamps, possibly irregular)

┌─────────────────────────────────────────────────────────┐
│  Input Embedding Layer                                   │
│  - Linear projection of flux values to model dimension   │
│  - Continuous time encoding (for irregular sampling)     │
│  - Positional encoding (sinusoidal or learned)           │
│  Output: h_0 ∈ R^{T × d_model}                         │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│  Detrending Module (Mamba-TSAD inspired)                 │
│  - Mamba block operating at coarse temporal resolution   │
│  - Predicts and removes low-frequency stellar trends     │
│  - Output: detrended features + trend estimate           │
│  Rationale: Stellar variability (rotation, spots) is     │
│  10-1000x larger than transit signals. Must be removed   │
│  before transit detection can work.                      │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│  Multi-Scale Mamba Backbone (5 layers)                   │
│                                                          │
│  ┌────────────────────────────────────────────────┐      │
│  │ Scale 1: Fine resolution (original timestep)   │      │
│  │ - Captures short-timescale features (transits, │      │
│  │   flares, granulation noise)                   │      │
│  │ - Mamba block with small state dimension       │      │
│  └────────────────────────────────────────────────┘      │
│                       │                                   │
│  ┌────────────────────▼───────────────────────────┐      │
│  │ Scale 2: Medium resolution (4x downsampled)    │      │
│  │ - Captures medium-timescale features (starspot │      │
│  │   modulation, orbital effects)                 │      │
│  │ - Mamba block with medium state dimension      │      │
│  └────────────────────────────────────────────────┘      │
│                       │                                   │
│  ┌────────────────────▼───────────────────────────┐      │
│  │ Scale 3: Coarse resolution (16x downsampled)   │      │
│  │ - Captures long-timescale features (long-term  │      │
│  │   trends, instrumental drift)                  │      │
│  │ - Mamba block with large state dimension       │      │
│  └────────────────────────────────────────────────┘      │
│                       │                                   │
│  ┌────────────────────▼───────────────────────────┐      │
│  │ Cross-scale fusion                             │      │
│  │ - Upsample coarse features to fine resolution  │      │
│  │ - Concatenate + linear projection              │      │
│  │ - Residual connection from input               │      │
│  └────────────────────────────────────────────────┘      │
│                                                          │
│  Repeated for 2 Mamba blocks (total 5 scale-aware       │
│  Mamba layers across the backbone)                       │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│  Sparse Attention Layer (1 layer)                        │
│  - Local windowed attention (window size ~200 points)    │
│  - Captures precise transit dip morphology               │
│  - Multi-head (4-8 heads)                                │
│  - Rationale: Transit dips have sharp ingress/egress     │
│    that Mamba's compressed state might blur. Attention   │
│    provides exact local pattern matching.                │
│  - Ratio: 1 attention per 5 Mamba (following hybrid      │
│    architecture literature)                              │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│  Dual-Head Output (Mamba-ProbTSF inspired)               │
│                                                          │
│  Head 1: Point Prediction                                │
│  - Linear layer → predicted flux ŷ_t                    │
│  - Trained with MSE loss                                 │
│                                                          │
│  Head 2: Variance Estimation (Aleatoric UQ)              │
│  - Linear layer → log(σ²_t)  (log-variance)            │
│  - Trained with Gaussian negative log-likelihood:        │
│    L = 0.5 * [log(σ²) + (y - ŷ)² / σ²]              │
│  - Captures data-dependent noise (aleatoric uncertainty) │
│  - High σ² = "this region of the light curve is noisy" │
└─────────────────────────────────────────────────────────┘
```

### 3.3 Hyperparameters (Initial Design)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| d_model | 128 | Small — 1D time series doesn't need large embeddings |
| n_mamba_layers | 5 | Sufficient depth for multi-scale learning |
| n_attention_layers | 1 | 1:5 ratio (literature-recommended) |
| mamba_state_dim | 64 | Balance between expressiveness and efficiency |
| attention_heads | 8 | Standard multi-head |
| attention_window | 201 | Matches "local view" size in AstroNet convention |
| dropout | 0.1 | For MC Dropout at inference |
| prediction_horizon | 1 | Next-step prediction (can extend to multi-step) |
| learning_rate | 1e-4 | Adam optimizer with cosine annealing |
| batch_size | 256 | Fits easily in GPU memory |
| epochs | 100 | With early stopping (patience=10) |

### 3.4 Model Size Estimate

- Embedding: 128 * 2 (input + output projection) ≈ 256 params
- Mamba layers: ~5 * (4 * d_model² + SSM params) ≈ 5 * 100K ≈ 500K
- Attention layer: 4 * d_model² + heads overhead ≈ 100K
- Output heads: 2 * d_model ≈ 256
- **Total: ~600K - 1M parameters** (very small by modern standards)

---

## 4. Anomaly Detection Layer

### 4.1 Prediction Residual Computation

```
For each timestep t:
    residual_t = actual_flux_t - predicted_flux_t
    normalized_residual_t = residual_t / σ_t  (normalize by predicted std)
```

### 4.2 Multi-Scale Residual Smoothing

Transit signals have a characteristic shape (box-like or U-shaped dip lasting hours). Point noise creates random residuals. Smoothing separates them.

```
residuals = [r_1, r_2, ..., r_T]

Smoothed residuals at multiple scales:
- Scale 1: Savitzky-Golay filter (window=11, short transits)
- Scale 2: Savitzky-Golay filter (window=51, medium transits)
- Scale 3: Savitzky-Golay filter (window=201, long transits)

Combined: max pooling across scales (detect transits at any duration)
```

### 4.3 Transit Anomaly Scoring

```
For each candidate anomaly region:
    1. Identify contiguous negative residual regions (flux dip)
    2. Compute anomaly score:
       - Depth: max absolute residual in the region
       - Duration: number of consecutive below-threshold points
       - Shape match: correlation with Mandel-Agol transit template
       - SNR: depth / local noise standard deviation
    3. Combined score = weighted sum of above
    4. Threshold: optimized on validation set (maximize F1)
```

### 4.4 Single-Transit Detection Mode

For unfolded light curves (no phase-folding):
```
1. Process full light curve through world model
2. Compute residuals
3. Apply sliding window transit-shape matching
4. Score each candidate window by:
   - Depth relative to predicted variance
   - Shape match to physical transit model
   - Duration consistency with expected transit times
5. Rank all detected events
6. Optional: fit Mandel-Agol model to top candidates for physical verification
```

---

## 5. Uncertainty Quantification Layer

### 5.1 Aleatoric Uncertainty (Data Noise)

- **Source:** Output variance head σ²_t
- **Interpretation:** "How noisy is the data at this point?"
- **High aleatoric regions:** Data gaps, scattered light, thruster firings, crowded fields
- **Usage:** Downweight anomalies in high-aleatoric regions (likely noise, not transits)

### 5.2 Epistemic Uncertainty (Model Ignorance)

- **Source:** MC Dropout — run T forward passes with dropout active at inference
- **Computation:**
  ```
  predictions = [model(x, dropout=active) for _ in range(T)]  # T=50
  epistemic_var = Var(predictions)  # variance across MC samples
  epistemic_mean = Mean(predictions)  # mean prediction
  ```
- **Interpretation:** "How confident is the model in its prediction?"
- **High epistemic regions:** Unusual stellar behavior, novel transit shapes, out-of-distribution data
- **Usage:** Flag high-epistemic anomalies as potentially interesting novel objects

### 5.3 Combined Confidence Score

```
For each detected candidate:
    anomaly_magnitude = |residual| / σ_aleatoric  # SNR of the anomaly
    model_confidence = 1 / (1 + σ_epistemic)      # inverse epistemic uncertainty
    
    confidence_score = anomaly_magnitude * model_confidence
    
    Interpretation:
    - High score = strong signal + model is confident = likely real transit
    - Low anomaly, any epistemic = probably not a transit
    - High anomaly, high epistemic = interesting anomaly, but model unsure = needs human review
```

### 5.4 Calibration

- Post-hoc calibration via Temperature Scaling (for comparison with ExoNet)
- Per-bin calibration analysis via reliability diagrams
- Expected Calibration Error (ECE) as summary statistic
- Selective prediction curves: accuracy vs. coverage at different uncertainty thresholds

---

## 6. Training Strategy

### 6.1 Phase 1: Self-Supervised World Model Training

```
Task: Next-step prediction (autoregressive)
Loss: Gaussian NLL = 0.5 * [log(σ²) + (y - ŷ)² / σ²]
Data: All available light curves (labeled + unlabeled)
      Can use unlabeled TESS data for scale
Goal: Learn stellar photometric behavior, not transit detection
```

### 6.2 Phase 2: Anomaly Detection Threshold Optimization

```
Task: Optimize transit detection thresholds on labeled validation set
Method: Grid search over anomaly score threshold to maximize F1
Data: Kepler DR25 labeled TCEs (validation split)
Goal: Translate prediction errors into transit/non-transit decisions
```

### 6.3 Phase 3: Transfer Learning (Kepler → TESS)

```
Task: Fine-tune world model on TESS light curves
Method: Freeze backbone, retrain detrending module + output heads
Data: TESS 2-minute cadence light curves
Goal: Adapt to TESS-specific systematics while preserving learned stellar behavior
```

### 6.4 Loss Function Design

```python
# Total loss
L_total = L_prediction + λ_var * L_variance_regularization

# Prediction loss (Gaussian NLL)
L_prediction = 0.5 * mean(log(σ²) + (y - ŷ)² / σ²)

# Variance regularization (prevent variance from collapsing or exploding)
L_variance_reg = mean(max(0, log(σ²) - log_var_max)) + mean(max(0, log_var_min - log(σ²)))
```

---

## 7. Baselines to Implement

### 7.1 Must-Have Baselines

| Baseline | Purpose | Implementation |
|----------|---------|----------------|
| **AstroNet-style CNN** | Classic architecture comparison | Reimplement from paper (2-column CNN) |
| **LSTM next-step predictor** | Non-SSM world model comparison | Same training protocol, LSTM backbone |
| **Transformer world model** | Ablation: Transformer vs Mamba | Same architecture, replace Mamba with self-attention |
| **Pure Mamba world model** | Ablation: pure vs hybrid | Remove attention layers |
| **CNN classifier** | Classification vs world-model paradigm | Same data, supervised classification |

### 7.2 Reference Baselines (From Literature)

| Baseline | Source | How to Compare |
|----------|--------|---------------|
| ExoMiner | Valizadegan et al. (2022) | Report their published numbers on same dataset |
| ExoNet | April 2026 | Report their published numbers |
| RAVEN | Hadjigeorghiou et al. (2025) | Report their published numbers |
| BLS (Box Least Squares) | Classical method | Implement or use astropy |

---

## 8. Implementation Plan

### 8.1 Technology Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Language | Python 3.10+ | Standard for ML + astronomy |
| Deep Learning | PyTorch 2.x | Mamba-ssm compatibility, flexibility |
| Mamba | mamba-ssm package | Official implementation |
| Astronomy | lightkurve, astropy | Standard astronomy Python stack |
| Data | numpy, pandas, h5py | Efficient light curve storage |
| Experiment Tracking | MLflow or Weights & Biases | Hyperparameter logging, reproducibility |
| Visualization | matplotlib, seaborn | Publication-quality figures |
| Testing | pytest | Ensure correctness |
| Config | YAML + dataclasses | Reproducible experiments |

### 8.2 Repository Structure (Planned)

```
ExoPlanet ML/
├── docs/
│   ├── RESEARCH_PLAN.md          # Master plan (this project's north star)
│   ├── LITERATURE_REVIEW.md      # Detailed literature review
│   ├── ARCHITECTURE.md           # This document
│   └── EXPERIMENTS.md            # Experimental design
├── exoveil/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── model_config.py       # Model hyperparameters (dataclass)
│   │   └── experiment_config.py  # Experiment settings
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py           # MAST/lightkurve download utilities
│   │   ├── preprocess.py         # Detrending, normalization, quality masking
│   │   ├── dataset.py            # PyTorch Dataset classes
│   │   ├── phase_fold.py         # Phase-folding for benchmark comparison
│   │   └── inject.py             # Single-transit injection for Experiment 3
│   ├── models/
│   │   ├── __init__.py
│   │   ├── world_model.py        # Main EXOVEIL model
│   │   ├── mamba_block.py        # Mamba layer wrapper
│   │   ├── attention_block.py    # Sparse attention layer
│   │   ├── detrending.py         # Detrending module
│   │   ├── multi_scale.py        # Multi-scale Mamba blocks
│   │   ├── output_heads.py       # Dual prediction + variance heads
│   │   └── baselines/
│   │       ├── cnn_classifier.py # AstroNet-style baseline
│   │       ├── lstm_world.py     # LSTM world model baseline
│   │       └── transformer_world.py  # Transformer-only world model
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── anomaly_scorer.py     # Prediction residual → anomaly scores
│   │   ├── transit_matcher.py    # Transit-shape matching
│   │   ├── single_transit.py     # Single-transit detection mode
│   │   └── candidate_ranker.py   # Uncertainty-aware ranking
│   ├── uncertainty/
│   │   ├── __init__.py
│   │   ├── mc_dropout.py         # MC Dropout inference
│   │   ├── calibration.py        # Temperature scaling, reliability diagrams
│   │   └── decomposed_uq.py     # Epistemic + aleatoric decomposition
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py            # AUC, F1, ECE, Brier, AP
│   │   ├── benchmark.py          # Standard benchmark evaluation
│   │   ├── ablation.py           # Ablation study runner
│   │   └── visualization.py      # Figures for paper
│   └── utils/
│       ├── __init__.py
│       ├── logging.py            # Experiment logging
│       ├── reproducibility.py    # Seed setting, deterministic ops
│       └── mandel_agol.py        # Transit model for injection + verification
├── scripts/
│   ├── download_data.py          # Download Kepler/TESS data
│   ├── preprocess.py             # Run preprocessing pipeline
│   ├── train_world_model.py      # Train the world model
│   ├── train_baseline.py         # Train baseline models
│   ├── detect_transits.py        # Run transit detection
│   ├── run_experiments.py        # Run all experiments
│   ├── generate_catalog.py       # Generate TESS candidate catalog
│   └── generate_figures.py       # Generate paper figures
├── configs/
│   ├── default.yaml              # Default hyperparameters
│   ├── ablation_*.yaml           # Ablation configurations
│   └── baseline_*.yaml           # Baseline configurations
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_model.py
│   ├── test_detection.py
│   ├── test_uncertainty.py
│   └── test_metrics.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_prototyping.ipynb
│   ├── 03_results_analysis.ipynb
│   └── 04_paper_figures.ipynb
├── requirements.txt
├── setup.py
├── README.md
└── CLAUDE.md                     # Instructions for Claude Code sessions
```

---

## 9. Critical Design Decisions and Rationale

| Decision | Chosen | Alternative | Why |
|----------|--------|-------------|-----|
| Paradigm | World model (prediction) | Classification | Novel; enables single-transit; learns from unlabeled data |
| Backbone | Hybrid Mamba-Transformer | Pure Transformer or pure Mamba | Best of both: Mamba efficiency + attention precision |
| Mamba:Attention ratio | 5:1 | Other ratios | Literature recommendation from hybrid architecture research |
| UQ method | MC Dropout + heteroscedastic | Deep ensembles, BNN | MC Dropout is cheapest and proven in astronomical ML |
| Anomaly scoring | Multi-scale residual + shape match | Simple threshold on residual | Transit signals have characteristic shape; exploit this |
| Primary dataset | Kepler DR25 | TESS | Cleaner labels, standard benchmark, fair comparison |
| Detrending | Learned (Mamba module) | External (Savitzky-Golay, CBVs) | End-to-end learning; adapts to each star |

---

## 10. Potential Failure Modes and Fallback Plans

| Failure | Detection | Fallback |
|---------|----------|----------|
| World model can't detect 100 ppm dips | Experiment 1 accuracy << ExoMiner | Add phase-folded input channel; or pivot to classification + UQ |
| Mamba package won't install | Build phase | Use Transformer-only world model; report as "future work" |
| Overfitting on small Kepler dataset | Val loss diverges from train | Data augmentation (noise injection, time shifting); reduce model size |
| MC Dropout degrades Mamba performance | Ablation shows large accuracy drop | Use Arbitrary Scan Masking (from MambaMIR) instead |
| Stellar variability overwhelms transit signal | High false positive rate | Strengthen detrending module; add physics-informed transit filter |
| Single-transit detection has low sensitivity | Experiment 3 results | Report honestly; this is expected for very shallow transits. Focus on detectable depth range. |

---

*This document defines the technical blueprint for EXOVEIL. Implementation follows this design. Deviations are documented in the Key Decisions Log (RESEARCH_PLAN.md, Section 12).*

*Last updated: 2026-05-21*
