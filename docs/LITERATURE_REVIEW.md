# Literature Review: Machine Learning for Exoplanet Transit Detection

**Project:** EXOVEIL  
**Last Updated:** 2026-05-21  
**Purpose:** Comprehensive review of the field, identification of gaps, positioning of our contributions

---

## 1. Problem Context

When an exoplanet passes in front of its host star (a "transit"), the star's brightness dips by a small amount (typically 100-10,000 parts per million). Space telescopes like Kepler and TESS produce light curves — time-series of brightness measurements — for hundreds of thousands of stars. The challenge: most detected dips are false positives caused by eclipsing binary stars, instrument noise, or other astrophysical phenomena. Machine learning systems classify whether a given signal is a real planet or not.

**Scale of the problem:**
- Kepler observed ~200,000 stars over 4 years, producing ~34,000 threshold crossing events (TCEs)
- TESS has observed 10+ million stars, producing 147,568+ TCEs
- 7,800+ TESS candidates remain unconfirmed
- Class imbalance: ~1:11 (real planets are rare)

---

## 2. Existing Systems (Classification-Based)

### 2.1 AstroNet (Shallue & Vanderburg, 2018)

**The pioneer.** First demonstration that deep learning could classify Kepler light curves.

- **Architecture:** 1D CNN with two convolutional columns — "global view" (full orbital period, 2,001 bins) and "local view" (zoomed transit, 201 bins). Max pooling → shared FC layers → sigmoid output.
- **Result:** 96% accuracy on Kepler data. Discovered Kepler-90i (8th planet in the Kepler-90 system).
- **Limitations:**
  - No uncertainty quantification — outputs a point-estimate probability
  - Requires phase-folded, pre-processed light curves (known period needed)
  - Cannot detect single-transit or aperiodic events
  - Binary classification only (planet vs not-planet)
  - No multi-modal input (only flux data)

### 2.2 ExoMiner (Valizadegan et al., 2022) — Current Gold Standard

- **Architecture:** Deep neural network processing multiple scalar and non-scalar diagnostic inputs from Data Validation (DV) reports. Multiple convolutional branches for: flux, centroid shift, odd-even transit comparison, secondary eclipse. Merged in FC layers.
- **Result:** Validated 301 new exoplanets from Kepler data.
- **Strengths:** Explainability via diagnostic branch analysis; learns from false positive cases.
- **Limitations:**
  - Requires substantial high-quality labeled data
  - Still a binary classifier without calibrated uncertainty
  - Dependent on Kepler/TESS pipeline's TCE pre-processing
  - Cannot process raw light curves or detect single transits

### 2.3 ExoMiner++ (Valizadegan et al., 2025)

- Extended ExoMiner to TESS 2-minute cadence data
- Additional diagnostic inputs: periodogram, flux trend, difference image, unfolded flux, spacecraft attitude
- Transfer learning from Kepler's clean labels to TESS's noisy labels
- Processed 147,568 TESS TCEs → 7,330 planet candidates

### 2.4 ExoMiner++ 2.0 (Martinho et al., 2026)

- Adapted ExoMiner++ to TESS Full-Frame Image (FFI) light curves
- Large-scale classification of hundreds of thousands of FFI transiting events
- Shows generalization to FFI domain

### 2.5 ExoNet (April 2026) — Most Recent, Closest Competitor

- **Architecture:** Late-fusion framework:
  - 1D CNNs for global and local light curve views (each → 256-d embeddings)
  - Stellar MLP (128-d embeddings)
  - 8-head Multi-Head Attention over temporal feature maps
  - Residual fusion head (640-d concatenation)
  - **Post-hoc Temperature Scaling calibration** ← FIRST calibration in the field
- **Result:** Test AUC = 0.9549, 86.3% accuracy on 7,585 labeled KOIs. Applied to 4,720 unconfirmed TESS candidates → 1,754 high-confidence signals, 52 habitable-zone candidates.
- **Critical finding for our work:** Before calibration, 37.5% of TESS candidates exceeded the 85% confidence threshold — implausibly optimistic. Temperature Scaling corrected this. **Proves calibration is a real problem in the field.**
- **Limitation:** Temperature Scaling is global (one parameter for entire model), not instance-level. No decomposition into epistemic vs aleatoric.

### 2.6 CNN-BiLSTM-Attention (2025)

- Hybrid CNN + bidirectional LSTM + attention mechanism
- F1 = 0.910 (vs 0.879 for CNN-only) on Kepler DR25
- Attention maps show focus on transit ingress/egress regions
- Inference: ~80ms per candidate
- Still a classifier, no UQ

### 2.7 RAVEN (Hadjigeorghiou et al., 2025)

- **Different approach:** Bayesian framework using Gradient Boosted Decision Trees + Gaussian Process classifiers
- Trained on **synthetic** planets and 8 astrophysical false-positive scenarios injected into TESS light curves
- AUC > 97% across all FP scenarios, 91% overall accuracy
- Validated 118 new exoplanets
- **Uses probabilistic Bayesian reasoning** — provides posterior probabilities
- **Limitation:** Classical ML, not deep learning. Limited scalability. Posteriors are not decomposed into epistemic/aleatoric.

---

## 3. Anomaly Detection / Generative Approaches

### 3.1 Dual-VAE for Anomalous Transits (Hones et al., 2021)

- **Closest to our "world model" concept for transits**
- TransitVAE models the main transit shape; ResidualVAE captures anomalous deviations
- Their sum reconstructs the input light curve
- Average precision 61.81% higher than raw data anomaly detection
- **Critical distinction:** Detects anomalies *within* transits (TTVs, moon transits), NOT transits themselves. Uses reconstruction, not temporal prediction.
- Only tested on fabricated data

### 3.2 Prediction-Based Anomaly Detection for Transients (Muthukrishna et al., 2022)

- **Our primary methodological inspiration**
- Two methods: parametric Bazin model + deep neural network predicting one timestep ahead
- Anomaly scores from prediction deviation
- AUCPR > 0.79 for most rare transient classes
- **Targets supernovae/transients, NOT exoplanet transits**
- Proves the paradigm works for astronomical time series — but nobody has applied it to transits

### 3.3 CLARA (2025) — Unsupervised Transit Detection

- Unsupervised Random Forests on TESS light curves
- Processed 87,000+ TESS SPOC light curves
- **Only 14.04% detection rate** (16 confirmed transits among 114 candidates)
- Demonstrates unsupervised detection is feasible but far less accurate than supervised
- Does not use neural generative models

### 3.4 Unsupervised Exploration of TESS (2023)

- Unsupervised Random Forests on TESS light curves
- Found anomalies: rapid pulsators, deep eclipsing binaries, irregular light curves from young stellar objects
- General anomaly detection, not transit-specific

### 3.5 Autoencoder "Oddballs" (2026)

- Autoencoders on transit **spectra** (atmospheric characterization), not photometric light curves
- Detects anomalous atmospheric compositions
- Operates on a different data modality entirely

---

## 4. Uncertainty Quantification in Astronomy ML

### 4.1 HA-MC Dropout for Variable Stars (2025)

- ASTROMER transformer encoder with Hierarchical Attention MC Dropout
- Applied to variable star classification (MACHO, OGLE-III, ATLAS datasets)
- Competitive with Deep Ensembles
- **Applied to variable star classification, NOT transit detection**
- Demonstrates MC Dropout works for astronomical time series — but nobody has applied it to transits

### 4.2 Transformer UQ for Misclassification Detection (2024)

- Combines transformer with uncertainty estimation
- Detects misclassified instances in stellar classification
- Not transit-specific

### 4.3 Conformal Prediction for Exoplanet Properties (2025)

- Applies conformal prediction to exoplanet mass/radius estimation
- Accounts for heteroscedastic non-Gaussian measurement errors
- Addresses property estimation, not transit detection

### 4.4 UQ for Atmospheric Retrieval (2025)

- Systematic comparison: DNNs, random forests, CNNs, conditional invertible neural networks, normalizing flows
- For atmospheric parameter retrieval from transmission spectroscopy
- Different domain (spectroscopy, not photometry)

### 4.5 Summary: UQ Gap

**No published work combines calibrated, decomposed uncertainty quantification (epistemic + aleatoric) with exoplanet transit detection/vetting.** This is one of the clearest gaps in the field.

---

## 5. Transformers & Foundation Models for Light Curves

### 5.1 ASTROMER (Donoso-Oliva et al., 2023)
- Self-supervised transformer pre-trained on 1.5M light curves (masked reconstruction, BERT-style)
- General-purpose embeddings for downstream classification
- Significantly outperforms LSTMs with <100 samples per class

### 5.2 Astromer 2 (2025/2026)
- Pre-trained on 1.5M MACHO light curves
- 15% F1 improvement over Astromer 1 on ATLAS
- Weighted per-sample embeddings from intermediate attention blocks

### 5.3 AstroCo (2025)
- Conformer-style: attention + depthwise convolutions + gating
- 70%/61% lower error than Astromer v1/v2 on MACHO R-band

### 5.4 Astroconformer (2024)
- Transformer for stellar surface gravity from Kepler light curves
- Captures long-range dependencies CNNs miss
- Not transit detection

### 5.5 FALCO (2026)
- Foundation model for astronomical light curves
- Transformer-based, self-supervised on Kepler data
- 95% accuracy for 8-class stellar variability classification
- 87% precision in flare identification
- Not applied to transit detection

### 5.6 Transformer for TESS FFI Transit Detection (2025)
- Multi-head self-attention directly on FFI light curves
- Does not require prior transit parameters
- Identified 214 new planetary system candidates (TESS sectors 1-26)
- **Only Transformer-based transit detection paper found**

### 5.7 Summary: Foundation Model Gap
- Foundation models exist for stellar classification but none fine-tuned for transit detection
- Self-supervised pre-training → anomaly-based detection (our approach) is unexplored

---

## 6. Mamba / State Space Models in Time Series

### 6.1 Mamba-TSAD (2024) — Anomaly Detection
- Joint selective SSM + detrending for time series anomaly detection
- Surpasses 12 baseline methods on real-world datasets
- Multi-stage detrending mechanism for non-stationary data
- **Directly inspires our detrending module design**

### 6.2 MAAT (2025) — Hybrid Anomaly Detection
- Mamba Adaptive Anomaly Transformer
- Sparse attention for association discrepancy + Mamba-SSM for reconstruction
- +5.2% precision, +12.5% recall over baselines
- **Inspires our hybrid Mamba-Attention design**

### 6.3 Mamba-ProbTSF (2025) — Probabilistic Forecasting
- Dual-network Mamba: one for point forecasts, one for variance estimation
- **Directly inspires our dual-head output design**

### 6.4 DynaMamba — Irregular Time Series
- Handles irregular clinical time series
- Separates observation, missingness, and temporal interval views
- **Relevant for handling astronomical data gaps**

### 6.5 Summary: Mamba Gap
- **Zero applications of Mamba to any astronomical time series**
- Strong track record in time-series anomaly detection (Mamba-TSAD, MAAT)
- Probabilistic forecasting capability demonstrated (Mamba-ProbTSF)
- Natural fit for irregular sampling (continuous-time formulation)

---

## 7. Identified Gaps (Summary)

| Gap # | Description | Evidence | Our Contribution |
|-------|-------------|----------|-----------------|
| **Gap 1** | No world-model-based transit detection | Every system is a classifier; Muthukrishna (2022) did prediction-based for transients only | Contribution 1: World-model paradigm |
| **Gap 2** | No calibrated decomposed UQ for transit detection | ExoNet (2026) only has global Temperature Scaling; HA-MC Dropout only for variable stars | Contribution 2: Decomposed UQ |
| **Gap 3** | No combined anomaly detection + UQ | Zero papers | Contributions 1+2 combined |
| **Gap 4** | No Mamba/SSM in astronomy | Zero papers in any astronomical application | Contribution 4: First Mamba in astronomy |
| **Gap 5** | No ML single-transit detection | All classifiers require phase-folding | Contribution 3: Single-transit capability |
| **Gap 6** | No foundation model fine-tuned for transit detection | ASTROMER/FALCO exist for classification, not transit vetting | Future work / extension |
| **Gap 7** | No epistemic UQ for follow-up prioritization | No system distinguishes "noisy data" from "novel object" | Contribution 2: Decomposed UQ |

---

## 8. Key Papers to Read in Full (Priority Order)

These 5 papers must be read carefully (not skimmed) before implementation:

1. **ExoMiner (Valizadegan et al., 2022)** — Gold standard. Understand exact data preprocessing, evaluation protocol, and reported metrics. We must replicate their experimental setup for fair comparison.
   - arXiv: 2111.10009

2. **ExoNet (April 2026)** — Closest competitor (has calibration). Understand Temperature Scaling implementation and calibration analysis. Our UQ must demonstrably improve on this.
   - arXiv: 2604.15560

3. **Muthukrishna et al. (2022)** — Our methodological inspiration. Understand prediction-based anomaly detection paradigm, how anomaly scores are computed, evaluation methodology.
   - MNRAS, Volume 517, Issue 1

4. **Hones et al. (2021)** — Closest to world-model idea for transits. Understand VAE approach, limitations, and how our temporal prediction differs from their reconstruction.
   - arXiv: 2111.08679

5. **RAVEN (Hadjigeorghiou et al., 2025)** — Bayesian UQ competitor. Understand their posterior probability computation and how our decomposed UQ differs.
   - arXiv: 2509.17645

### Secondary Reading (Architecture Inspiration):
6. Mamba-TSAD (2024) — Detrending module design. arXiv: 2405.19823
7. MAAT (2025) — Hybrid Mamba-Attention for anomaly detection. arXiv: 2502.07858
8. Mamba-ProbTSF (2025) — Dual-head probabilistic output. arXiv: 2503.10873

---

## 9. Positioning Statement

Our work occupies a unique position in the literature:

- **vs. ExoMiner/AstroNet/ExoNet:** We reframe transit detection from classification to prediction-based anomaly detection, enabling single-transit detection and decomposed UQ. These are new capabilities, not incremental improvements.
- **vs. Muthukrishna et al. (2022):** We apply their prediction-based paradigm to exoplanet transits (they only did supernova transients), with the added challenge of detecting much subtler signals (100 ppm vs 1+ magnitude).
- **vs. Hones et al. (2021):** We use temporal prediction (what comes next?) not reconstruction (what does this look like?), and we detect transits themselves, not anomalies within transits.
- **vs. RAVEN:** We provide deep-learning-based decomposed UQ (epistemic + aleatoric separately) rather than classical Bayesian posteriors, with better scalability.
- **vs. ASTROMER/FALCO:** We apply self-supervised prediction to transit detection specifically, not general stellar classification.

**In summary:** No existing work combines (a) prediction-based anomaly detection, (b) decomposed uncertainty quantification, (c) selective state space models, and (d) single-transit detection capability for exoplanet discovery. Each of these has been explored in adjacent domains but never brought together for transit vetting.

---

*This document will be updated as new relevant papers are discovered. Google Scholar alerts active for: "exoplanet transit detection machine learning", "Mamba time series", "state space model astronomy".*

*Last updated: 2026-05-21*
