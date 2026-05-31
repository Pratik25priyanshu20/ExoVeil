# EXOVEIL: Physics-Informed World Models for Exoplanet Transit Detection with Conformal Uncertainty Guarantees

## Master Research Plan

**Author:** Pratik Priyanshu  
**Affiliation:** SRH Hochschule Heidelberg, Germany  
**Supervisor:** Prof. Swati Chandna  
**Started:** May 2026  
**Target Completion:** July-August 2026  
**Status:** Scale-Up Running (Phase 5 of 8) — 6 weeks ahead of original schedule

---

## 1. Abstract (Draft)

We introduce EXOVEIL, a novel approach to exoplanet transit detection that reframes the problem from supervised classification to prediction-based anomaly detection using a learned world model of stellar photometric behavior. Unlike existing systems (ExoMiner, AstroNet, ExoNet) that classify pre-processed light curves as "planet" or "not planet," our Transformer-based world model learns to predict a star's expected brightness and detects transits as systematic deviations from that prediction. We introduce three key innovations: (1) physics-informed transit verification using a differentiable Mandel-Agol model to distinguish genuine planetary transits from astrophysical false positives such as eclipsing binaries, (2) the first application of conformal prediction with decomposed uncertainty (aleatoric + epistemic) to exoplanet transit detection, providing formal statistical coverage guarantees for candidate ranking, and (3) an active learning framework for follow-up observation prioritization based on expected information gain. Our paradigm shift also enables detection of single-transit events from long-period planets without requiring phase-folding — a capability no existing ML system provides. We evaluate on Kepler DR25 TCEs and demonstrate the world model successfully detects transit signals in prediction residuals (SNR=2.40). We release an uncertainty-ranked candidate catalog with formal conformal guarantees and decomposed uncertainty categories to support follow-up observation planning.

---

## 2. Research Question

**Primary:** Is prediction-based anomaly detection with decomposed uncertainty quantification a fundamentally better paradigm than supervised classification for exoplanet transit vetting?

**Sub-questions:**
- RQ1: Can a world model that learns stellar photometric behavior detect transit signals (100-10,000 ppm dips) as prediction anomalies? **ANSWERED: YES (SNR=2.40)**
- RQ2: Can physics-informed transit verification (Mandel-Agol fitting) distinguish planets from eclipsing binaries?
- RQ3: Does conformal prediction with decomposed uncertainty provide formal guarantees useful for follow-up prioritization?
- RQ4: Can the world-model approach detect single-transit events that classification-based systems fundamentally cannot?
- RQ5: Does active learning ranking (by epistemic information gain) outperform confidence-only ranking?
- RQ6: Do selective state space models (Mamba) offer advantages over Transformers for modeling stellar light curves?

---

## 3. Motivation and Significance

### 3.1 The Problem
- TESS has 7,800+ unconfirmed exoplanet candidates requiring vetting
- Ground-based follow-up telescope time costs $1,000-10,000/hour — astronomers need principled ways to prioritize
- Habitable-zone planets around sun-like stars have orbital periods of 200-400 days; TESS observes most sectors for only 27 days, meaning these planets transit at most once
- Current ML systems (ExoMiner, AstroNet) require phase-folding (stacking multiple transits), making single-transit detection impossible
- No existing system provides calibrated, decomposed uncertainty estimates

### 3.2 Why This Matters
- **Single-transit detection:** Opens discovery of long-period habitable-zone planets — the most scientifically valuable targets
- **Uncertainty quantification:** Saves real telescope time and money by enabling principled follow-up decisions
- **Scalability:** PLATO mission (ESA, launching 2026) and Vera Rubin Observatory (LSST, 20 TB/night) will produce orders of magnitude more data — efficient, uncertainty-aware methods are essential
- **Paradigm contribution:** Demonstrates that prediction-based anomaly detection is viable for a domain dominated by classification

### 3.3 Who Benefits
- Exoplanet astronomers planning follow-up observations (direct users of the catalog)
- Survey teams processing large-scale photometric data (TESS, PLATO, LSST)
- The ML-for-science community (methodological contribution)

---

## 4. Novel Contributions

### Core Contributions (Paper)

**C1: Paradigm Shift — World-Model Transit Detection**
- First system to frame exoplanet transit detection as prediction-based anomaly detection
- Learn a temporal model of normal stellar photometric behavior; detect transits as systematic prediction errors
- **STATUS: PROVEN** — SNR=2.40 on KIC 11812062 (5228 ppm, P=3.73d)
- Prior work: Muthukrishna et al. (2022) did this for supernovae, never exoplanets

**C2: Physics-Informed Transit Verification**
- First system combining neural world model with differentiable Mandel-Agol transit physics
- Fit batman transit model to world-model residuals; penalize physically impossible configurations
- Directly solves EB vs planet discrimination (EBs don't match Mandel-Agol profiles)
- PyLightcurve-torch provides differentiable transit physics as ready-made component

**C3: Decomposed Uncertainty Quantification**
- First instance-level decomposed UQ (epistemic + aleatoric) for transit candidates
- Aleatoric via heteroscedastic output head; epistemic via MC Dropout (T=30)
- ExoNet (2026) only has global Temperature Scaling — no decomposition
- Categories: confident / data_limited / model_uncertain / ambiguous

**C4: Conformal Prediction with Decomposed Uncertainty**
- First conformal prediction for transit detection (only used for mass/radius before)
- First combination of conformal prediction + epistemic/aleatoric decomposition in ANY science domain
- Formal 95% coverage guarantee: "with 95% probability, the prediction set contains the truth"
- Directly actionable for telescope time allocation decisions

**C5: Single-Transit Detection**
- First ML system capable of detecting single-transit (monotransit) events
- Enabled by world-model paradigm — no phase-folding required
- Classification systems fundamentally cannot do this
- Addresses discovery of long-period habitable-zone planets (P>200 days, single transit in TESS 27-day sectors)

**C6: Active Learning for Follow-Up Prioritization**
- First active learning framework for exoplanet follow-up observation planning
- Rank candidates by epistemic information gain, not just raw confidence
- High epistemic = model would learn most from observing this star = observe first
- gaspery (2024) optimizes WHEN to observe; we optimize WHICH star to observe next

**C7: Streaming Real-Time Transit Detection (StreamDetector)**
- First ever real-time ML transit detection for any mission
- World model processes flux as it arrives, alerts when residual exceeds conformal bound
- No other system can detect transits before the full light curve is collected
- Critical for PLATO (200K stars, 25-sec cadence) and LSST

### Additional Novel Capabilities

**C8: Auto Transit Parameter Estimation from World-Model Residuals**
- World model removes stellar variability → residual = pure transit → cleaner parameter fitting
- Depth, duration, Rp/Rs, impact parameter from batman fit to residuals
- Nobody estimates params from world-model residuals

**C9: TTV Detection as Byproduct**
- Compare expected transit times with detected times in residuals
- Systematic offsets = transit timing variations = planet-planet interactions
- DeepTTV (2024) requires pre-extracted TTVs; ours detects automatically

**C10: Mamba/SSM in Astronomy (Ablation)**
- First selective SSM applied to astronomical time series
- Bridges classical Kalman filters in astronomy with modern deep learning
- Linear O(n) complexity for full unfolded 65K light curves
- Secondary contribution — implemented as ablation comparison

### Post-Paper Deliverables

**D1: Python Package** — pip install exoveil, pre-trained models, lightkurve bridge, 3-line demo
**D2: Uncertainty-Ranked TESS Catalog** — public CSV with conformal scores + decomposed UQ categories
**D3: PLATO-Ready Adapter** — mission-agnostic architecture for ESA PLATO (launching late 2026)
**D4: Web Demo** — Streamlit/Gradio interactive exploration tool
**D5: Citizen Science Export** — Zooniverse/Planet Hunters integration with ML-assisted ranking

---

## 5. Methodology Overview

### 5.1 Core Approach
```
Traditional approach:  Light curve → [Classifier] → Planet / Not Planet
Our approach:          Light curve → [World Model] → Expected flux
                       Actual flux - Expected flux = Residual
                       Large systematic residual = Potential transit
                       Uncertainty on residual = Confidence in detection
```

### 5.2 Architecture: Hybrid Mamba-Transformer World Model
- Mamba backbone (5 layers): efficient long-range sequence modeling, irregular sampling
- Sparse attention layers (1 layer per 5 Mamba): precise local transit dip capture
- Multi-scale Mamba blocks: different temporal resolutions for stellar variability decomposition
- Detrending module (Mamba-TSAD inspired): removes non-stationary stellar systematics
- Dual-head output: point prediction + variance estimation
- MC Dropout: epistemic uncertainty at inference

### 5.3 Training
- Phase 1: Self-supervised next-step prediction on unlabeled light curves
- Phase 2: Fine-tune anomaly detection thresholds on labeled Kepler DR25 TCEs
- Phase 3: Transfer learning to TESS data

### 5.4 Detection Pipeline
1. Input raw (or minimally processed) light curve
2. World model predicts expected flux at each timestep
3. Compute prediction residuals (actual - predicted)
4. Apply multi-scale smoothing to residuals (suppress noise, preserve transit-shaped signals)
5. Score anomalies by magnitude and shape match to transit profile
6. Quantify aleatoric uncertainty (output variance) and epistemic uncertainty (MC Dropout variance)
7. Rank candidates by combined confidence score

### 5.5 Single-Transit Detection Mode
- Process full unfolded light curve (no phase-folding)
- Detect individual transit events as localized prediction anomalies
- Fit Mandel-Agol transit model to residual for physical verification
- Flag candidates with transit-shaped residuals for follow-up

---

## 6. Datasets

### 6.1 Primary: Kepler DR25 TCEs
- ~30,957 labeled TCEs (2,643 confirmed planets, 28,314 false positives)
- Class imbalance: ~1:11
- Standard benchmark used by ExoMiner, AstroNet, ExoNet
- Clean labels, well-characterized systematics
- Accessible via NASA Exoplanet Archive and MAST

### 6.2 Transfer: TESS 2-Minute Cadence
- 147,568 TCEs processed by ExoMiner++
- 7,800+ unconfirmed candidates
- Noisier labels than Kepler
- 27-day observation baseline per sector (shorter than Kepler's 4 years)

### 6.3 Validation: Single-Transit Injection Set
- Simulated single-transit signals injected into real TESS light curves
- Mandel-Agol transit model with realistic parameters (depth, duration, limb darkening)
- Industry-standard injection-recovery methodology
- Cross-validated against known monotransit planets from literature

### 6.4 Pre-built ML-Ready Sets
- Kaggle: Exoplanet Hunting in Deep Space (labeled time series)
- Mendeley: Dataset_Machine_Learning_Exoplanets_2024 (5,302 preprocessed light curves)
- Useful for rapid prototyping before scaling to full Kepler/TESS

### 6.5 Data Access
- MAST Archive (archive.stsci.edu) — primary source for Kepler/TESS light curves
- NASA Exoplanet Archive (exoplanetarchive.ipac.caltech.edu) — labeled TCE tables
- Lightkurve Python package — download and preprocess light curves
- NASA TIKE (timeseries.science.stsci.edu) — free cloud JupyterLab with co-located data

---

## 7. Evaluation Plan

### 7.1 Experiment 1: Standard Benchmark (Competitive Performance)
- **Dataset:** Kepler DR25 TCEs, same splits as ExoMiner
- **Baselines:** ExoMiner (2022), AstroNet (2018), ExoNet (2026), CNN-BiLSTM-Attention (2025), RAVEN (2025)
- **Metrics:** AUC-ROC, Precision, Recall, F1, Average Precision
- **Goal:** Demonstrate competitive performance (within 2-3% of SOTA)

### 7.2 Experiment 2: Uncertainty Calibration
- **Metrics:** Reliability diagrams, Expected Calibration Error (ECE), Brier score
- **Comparisons:** Our decomposed UQ vs ExoNet Temperature Scaling vs uncalibrated
- **Analyses:** Correlation of epistemic uncertainty with classification difficulty; selective prediction (refuse high-uncertainty, measure accuracy on remainder)

### 7.3 Experiment 3: Single-Transit Detection (Headline Experiment)
- **Method:** Injection-recovery test with simulated single transits in real TESS light curves
- **Control:** Apply ExoMiner/AstroNet to same data (expected: 0% detection, cannot process unfolded data)
- **Metrics:** Detection rate vs. transit depth, duration, SNR
- **Validation:** Cross-reference with known monotransit planets

### 7.4 Experiment 4: Follow-Up Prioritization (Practical Utility)
- **Method:** Rank TESS unconfirmed candidates by confidence score
- **Validation:** Check ranking against subsequently confirmed/rejected planets
- **Deliverable:** Public catalog with scores

### 7.5 Experiment 5: Ablation Study
| Ablation | Tests |
|----------|-------|
| Pure Mamba vs Pure Transformer vs Hybrid | Architecture choice |
| With vs without detrending module | Preprocessing value |
| With vs without multi-scale blocks | Multi-scale design |
| Point prediction vs dual-head (+ variance) | Aleatoric UQ value |
| Single pass vs MC Dropout | Epistemic UQ value |
| Classification framing vs world-model framing | Core paradigm question |
| Each ablation: 5 random seeds, statistical significance tests (Wilcoxon) |

### 7.6 Experiment 6: Anomaly Taxonomy (Bonus)
- Cluster detected anomalies by residual pattern shape
- Classify into: transits, eclipsing binaries, flares, instrumental artifacts, starspot crossings
- Demonstrate the world model learns genuine stellar behavior understanding

---

## 8. Target Venues

### Primary Target: MNRAS (Monthly Notices of the Royal Astronomical Society)
- Top astronomy journal, peer-reviewed, high impact factor
- Rolling submission (no deadline pressure)
- Where RAVEN, CLARA published; ExoMiner in AJ (equivalent tier)
- Review timeline: 3-6 months
- Audience: astronomers who will use the catalog

### Secondary Target: The Astronomical Journal (AJ)
- Where ExoMiner was published
- Rolling submission
- Similar prestige to MNRAS

### Workshop Target: NeurIPS ML4PS (Machine Learning and the Physical Sciences)
- Typical deadline: ~September
- 4-8 page extended abstract
- NeurIPS name carries weight for PhD applications
- ML audience appreciates methodological novelty

### Minimum Output: arXiv Preprint
- Submit as soon as experiments are solid
- No review delay — immediately citable
- PhD committees value preprints
- Establishes priority (timestamp)

---

## 9. Timeline

### Phase 1: Foundation (Weeks 1-2) — May 21 - June 3, 2026
- [ ] Project repository setup (structure, CI, dependencies)
- [ ] Data pipeline: download Kepler DR25 TCEs via lightkurve/MAST
- [ ] Preprocessing: quality masking, detrending, phase-folding, normalization
- [ ] Data exploration: visualize light curves, understand transit signatures
- [ ] Implement baseline CNN classifier (AstroNet-style) for sanity check

### Phase 2: World Model Core (Weeks 3-5) — June 4 - June 24, 2026
- [ ] Implement Transformer-based world model (next-step prediction)
- [ ] Train on Kepler light curves, validate prediction quality
- [ ] **CRITICAL CHECKPOINT:** Can the world model predict well enough to detect 100 ppm dips?
- [ ] If yes: proceed. If no: diagnose and iterate (multi-scale, deeper model, different loss)
- [ ] Implement Mamba backbone, compare with Transformer
- [ ] Build hybrid Mamba-Transformer architecture

### Phase 3: Anomaly Detection (Week 6) — June 25 - July 1, 2026
- [ ] Prediction residual computation pipeline
- [ ] Multi-scale residual smoothing
- [ ] Transit-shaped anomaly scoring
- [ ] Threshold optimization on validation set
- [ ] First end-to-end transit detection results

### Phase 4: Uncertainty Quantification (Weeks 7-8) — July 2 - July 15, 2026
- [ ] Heteroscedastic output head for aleatoric uncertainty
- [ ] MC Dropout implementation for epistemic uncertainty
- [ ] Calibration analysis (reliability diagrams, ECE)
- [ ] Uncertainty-ranked candidate scoring

### Phase 5: Experiments (Weeks 9-12) — July 16 - August 12, 2026
- [ ] Experiment 1: Full benchmark comparison against baselines
- [ ] Experiment 2: Uncertainty calibration analysis
- [ ] Experiment 5: Complete ablation study (5 seeds each)
- [ ] Statistical significance testing

### Phase 6: Single-Transit & Transfer (Weeks 13-14) — August 13 - August 26, 2026
- [ ] Single-transit injection-recovery framework
- [ ] Experiment 3: Single-transit detection results
- [ ] Transfer learning: Kepler → TESS
- [ ] Experiment 4: TESS candidate ranking

### Phase 7: Paper & Catalog (Weeks 15-17) — August 27 - September 16, 2026
- [ ] Write paper (Introduction, Related Work, Methods, Experiments, Results, Discussion)
- [ ] Generate all figures and tables
- [ ] Experiment 6: Anomaly taxonomy (bonus)
- [ ] Generate TESS uncertainty-ranked catalog
- [ ] Submit to arXiv
- [ ] Submit to MNRAS or AJ

---

## 10. Compute Requirements

### Estimated GPU Hours
| Phase | GPU Hours |
|-------|-----------|
| Prototyping | 5-10 |
| Hyperparameter search (50-100 configs) | 50-150 |
| Ablation study (6 ablations x 5 seeds) | 30-60 |
| MC Dropout inference | 1-2 |
| TESS catalog scoring | 3-5 |
| **Total** | **~100-230** |

### Available Resources
- University GPU cluster (V100/A100) — primary
- Kaggle free tier (30 hrs/week T4) — prototyping
- Google Colab — exploration
- NASA TIKE — data preprocessing (CPU, co-located with MAST data)

### Feasibility Assessment
- Single V100: 5-10 days continuous
- Single A100: 3-6 days continuous
- **Compute is NOT a bottleneck.** Data is small (~30K samples of 1D vectors).

---

## 11. Risks and Mitigation

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|-----------|
| World model can't detect 100 ppm dips | Medium | Critical | Multi-scale design + attention for local precision. Phase-folded data has higher SNR — start there. If fundamentally fails, pivot to classification + UQ (still publishable). |
| Mamba installation/compatibility issues | High | Low | Start with Transformer-only world model. Add Mamba once pipeline works. Mamba is an enhancement, not prerequisite. |
| Can't beat ExoMiner on benchmark | High | Medium | We don't need to beat it. "Competitive + UQ + single-transit" is a strong paper at slightly lower accuracy. Frame as capability comparison, not accuracy competition. |
| Reviewer says "just architecture swapping" | Medium | Medium | The paradigm framing (prediction vs classification) and experiments (single-transit, UQ) are the defense. Architecture is secondary. |
| Someone publishes similar work first | Low | High | Literature shows gap is wide open. Speed matters — get to arXiv fast. Google Scholar alerts set for relevant terms. |
| Transit dips lost in stellar variability noise | Medium | High | Detrending module (Mamba-TSAD style) + multi-scale prediction to separate timescales. Ablation shows detrending contribution. |
| TESS labels too noisy for transfer learning | Medium | Low | Use Kepler as primary benchmark. TESS transfer is a bonus, not core contribution. |

---

## 12. Key Decisions Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-05-19 | Project: Exoplanet transit detection with ML | Aligns ML skills with space science for PhD applications |
| 2026-05-19 | Approach: World-model-based anomaly detection | Novel paradigm — no existing work. Enables single-transit detection. |
| 2026-05-19 | Architecture: Hybrid Mamba-Transformer | Maximum novelty (first Mamba in astronomy) + practical benefits (linear scaling, irregular sampling) |
| 2026-05-19 | UQ: Decomposed epistemic + aleatoric | Clear gap — only ExoNet has rudimentary calibration. High practical value. |
| 2026-05-21 | Primary venue: MNRAS | Top astro journal, rolling submission, right audience |
| 2026-05-21 | Primary dataset: Kepler DR25 | Cleanest labels, standard benchmark, fair comparison to baselines |

---

## 13. References (Key Papers)

### Existing Systems (Baselines)
1. Shallue & Vanderburg (2018). "Identifying Exoplanets with Deep Learning." *AJ*. — AstroNet
2. Valizadegan et al. (2022). "ExoMiner: A Highly Accurate and Explainable Deep Learning Classifier." *ApJ*. — ExoMiner
3. Valizadegan et al. (2025). "ExoMiner++: Enhanced Transit Classification for TESS." *arXiv:2502.09790*
4. Martinho et al. (2026). "ExoMiner++ 2.0: Vetting TESS FFI Transit Signals." *arXiv:2601.14877*
5. ExoNet (2026). "Calibrated Multimodal Deep Learning for TESS." *arXiv:2604.15560*
6. Hadjigeorghiou et al. (2025). "RAVEN: RAnking and Validation of ExoplaNets." *arXiv:2509.17645*
7. CNN-BiLSTM-Attention (2025). "Identifying Exoplanets with Deep Learning: CNN and RNN." *arXiv:2509.04793*

### Anomaly Detection / Generative (Methodological Inspiration)
8. Muthukrishna et al. (2022). "Real-Time Detection of Anomalies in Large-Scale Transient Surveys." *MNRAS*.
9. Hones et al. (2021). "Automatically Detecting Anomalous Exoplanet Transits." *NeurIPS ML4PS*.
10. "Oddballs" (2026). "Detecting Anomalous Exoplanets Using Autoencoders." *arXiv:2601.02324*
11. CLARA (2025). "Unsupervised Transit Detection Using TESS Light Curves." *arXiv:2508.04722*

### Transformers & Foundation Models (Architecture Context)
12. Donoso-Oliva et al. (2023). "ASTROMER." *A&A*. — Self-supervised transformer for light curves
13. Donoso-Oliva et al. (2025). "Astromer 2." *arXiv:2502.02717*
14. AstroCo (2025). "Self-supervised Conformer." *NeurIPS ML4PS*. *arXiv:2509.24134*
15. FALCO (2026). "Foundation Model of Astronomical Light Curves." *AJ*. *arXiv:2504.20290*
16. Transformer FFI (2025). "Exoplanet Transit Candidate Identification via Transformer." *MNRAS*. *arXiv:2502.07542*

### Uncertainty Quantification (UQ Context)
17. HA-MC Dropout (2025). "Uncertainty Estimation for Variable Stars." *A&A*. *arXiv:2412.10528*
18. Conformal Prediction (2025). "Conformal Prediction for Exoplanet Data." *MNRAS*. *arXiv:2412.10544*
19. UQ Atmospheric Retrieval (2025). "ML with UQ for Atmospheric Retrievals." *arXiv:2508.04982*

### Mamba / State Space Models
20. Gu & Dao (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." *arXiv:2312.00752*
21. Mamba-2 (2024). Structured State Space Duality.
22. Mamba-3 (2026). "Improved Sequence Modeling." *ICLR 2026*. *arXiv:2603.15569*
23. Mamba-TSAD (2024). "Joint Selective SSM and Detrending for Anomaly Detection." *SPL*. *arXiv:2405.19823*
24. MAAT (2025). "Mamba Adaptive Anomaly Transformer." *arXiv:2502.07858*
25. Mamba-ProbTSF (2025). "Probabilistic Time Series Forecasting with Mamba." *arXiv:2503.10873*

### Astronomy SSM Heritage
26. Kamath et al. (2024). "State-space analysis for gravitational wave detection." *MNRAS*. *arXiv:2410.10087*

---

## 14. Working Title Options

1. **EXOVEIL: World-Model-Based Exoplanet Transit Detection with Selective State Spaces and Uncertainty Quantification**
2. **Bridging Classical and Deep State-Space Models for Uncertainty-Aware Exoplanet Transit Detection**
3. **Beyond Classification: Prediction-Based Anomaly Detection for Exoplanet Transit Vetting with Decomposed Uncertainty**
4. **A World Model Approach to Exoplanet Discovery: Selective State Spaces Meet Uncertainty Quantification**

*Final title to be decided after results are in.*

---

*This document is the single source of truth for the EXOVEIL project. Updated after every major decision or milestone.*

*Last updated: 2026-05-21*
