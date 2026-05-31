# EXOVEIL: Experimental Design Document

**Project:** EXOVEIL  
**Last Updated:** 2026-05-21  
**Status:** Design Phase

---

## 1. Experimental Philosophy

Every experiment must answer a specific question. We do not run experiments "to see what happens." Each experiment has:
- A hypothesis
- A clear protocol
- Pre-defined success/failure criteria
- Statistical rigor (multiple seeds, significance tests)

---

## 2. Experiment 1: Standard Benchmark Comparison

### Question
Can the world-model approach achieve competitive transit detection accuracy against state-of-the-art classifiers?

### Hypothesis
The world model will achieve within 3% AUC-ROC of ExoMiner on the Kepler DR25 benchmark while providing additional capabilities (UQ, single-transit detection) that classifiers lack.

### Protocol

**Dataset:** Kepler DR25 TCEs
- ~30,957 labeled TCEs (2,643 confirmed planets, 28,314 false positives)
- Use ExoMiner's published data splits if available; otherwise stratified split (60/20/20)
- No star-level leakage between splits

**Our Models:**
- EXOVEIL (full hybrid Mamba-Transformer world model)
- EXOVEIL-T (Transformer-only world model, ablation)
- EXOVEIL-M (Mamba-only world model, ablation)

**Implemented Baselines:**
- AstroNet-style CNN classifier (reimplemented)
- LSTM world model (same training protocol, LSTM backbone)
- CNN classifier with same world-model framing

**Literature Baselines (reported numbers):**
| System | AUC-ROC | Precision | Recall | F1 | Source |
|--------|---------|-----------|--------|-----|--------|
| ExoMiner | ~0.98 | ~0.96 | ~0.93 | ~0.95 | Valizadegan 2022 |
| ExoNet | 0.9549 | - | - | 0.863 (acc) | April 2026 |
| AstroNet | ~0.96 | - | - | ~0.96 (acc) | Shallue 2018 |
| CNN-BiLSTM-Att | - | - | - | 0.910 | 2025 |
| RAVEN | >0.97 | - | - | 0.91 (acc) | Hadjigeorghiou 2025 |

**Metrics:**
- Primary: AUC-ROC, Average Precision (AP)
- Secondary: Precision, Recall, F1 (at optimized threshold)
- Additional: Precision-Recall curve, ROC curve

**Statistical Rigor:**
- 5 random seeds per model
- Report mean ± std for all metrics
- Wilcoxon signed-rank test for pairwise comparisons (p < 0.05)

### Success Criteria
- AUC-ROC ≥ 0.93 (within ~5% of ExoMiner)
- If AUC-ROC ≥ 0.95: strong result
- If AUC-ROC < 0.90: world-model approach needs significant improvement or paradigm pivot

### Failure Plan
If the world model fundamentally cannot compete:
1. Diagnose: Is it the architecture or the paradigm?
   - Run ablation: same Mamba-Transformer but trained as classifier → if this works, the paradigm is the issue
2. Pivot option: Use classifier + our UQ contributions (still publishable, weaker novelty)
3. Investigate: What types of transits are missed? Shallow? Short? Grazing?

---

## 3. Experiment 2: Uncertainty Calibration

### Question
Are our decomposed uncertainty estimates well-calibrated and practically useful for distinguishing confident detections from uncertain ones?

### Hypothesis
Our decomposed UQ (aleatoric + epistemic) provides better calibration than ExoNet's Temperature Scaling and enables meaningful selective prediction.

### Protocol

**2a: Calibration Analysis**

Metrics:
- **Expected Calibration Error (ECE):** Bin predictions into 10-15 buckets by confidence; compute |accuracy - confidence| weighted by bucket size. Lower is better.
- **Maximum Calibration Error (MCE):** Worst-case bin miscalibration
- **Brier Score:** Mean squared error of probabilistic predictions
- **Reliability Diagram:** Plot per-bin accuracy vs confidence (ideal = diagonal)

Comparisons:
| Method | Description |
|--------|-------------|
| EXOVEIL (uncalibrated) | Raw anomaly scores |
| EXOVEIL + Temperature Scaling | Post-hoc global calibration (ExoNet's method) |
| EXOVEIL (decomposed UQ) | Our full method with epistemic + aleatoric |
| ExoNet (Temperature Scaling) | Literature baseline (reported numbers) |
| Uncalibrated CNN classifier | No calibration baseline |

**2b: Uncertainty Decomposition Analysis**

For each test prediction, record:
- Aleatoric uncertainty (output variance)
- Epistemic uncertainty (MC Dropout variance, T=50 passes)
- Correct/incorrect classification
- Ground truth label
- SNR of the transit (if planet)

Analyses:
- Scatter plot: aleatoric vs epistemic uncertainty, colored by correct/incorrect
- Histogram: epistemic uncertainty distribution for easy vs hard cases
- Correlation: epistemic uncertainty vs SNR (expect: higher uncertainty for low-SNR transits)
- Correlation: epistemic uncertainty vs planet type (expect: higher for grazing, blended)

**2c: Selective Prediction**

- Rank predictions by confidence (low uncertainty first)
- Plot: accuracy vs coverage (what % of predictions we keep)
- Expected: accuracy increases monotonically as we reject uncertain predictions
- Report: "At 90% coverage, accuracy is X%. At 95% accuracy, coverage is Y%."
- Compare our selective prediction curve with ExoNet's Temperature Scaling

### Success Criteria
- ECE < 0.05 (well-calibrated)
- Reliability diagram close to diagonal
- Selective prediction: accuracy > 95% when rejecting bottom 20% uncertain cases
- Clear separation of epistemic/aleatoric in scatter plots
- Epistemic uncertainty correlates with actual difficulty (r > 0.3)

---

## 4. Experiment 3: Single-Transit Detection (Headline Experiment)

### Question
Can the world model detect single-transit events that classification-based systems fundamentally cannot?

### Hypothesis
The world model can detect injected single transits with >50% recovery rate for transit depths >500 ppm, while classification-based systems achieve 0% (by design, they require phase-folding).

### Protocol

**3a: Transit Injection**

Generate synthetic single transits and inject into real TESS light curves:

Parameters for injection:
| Parameter | Range | Distribution |
|-----------|-------|-------------|
| Transit depth | 100 - 10,000 ppm | Log-uniform |
| Transit duration | 1 - 12 hours | Uniform |
| Ingress/egress shape | Mandel-Agol model | Physical (limb darkening) |
| Orbital period | >100 days (single transit in TESS 27-day sector) | - |
| Impact parameter | 0 - 1 | Uniform |
| Limb darkening | Quadratic law, coefficients from stellar parameters | Physical |

Number of injections: 1,000 light curves × 1 transit each
Host stars: Real TESS light curves (quiet stars with no known transits)

**3b: Detection Test**

Apply to each injected light curve:
1. EXOVEIL world model → detect anomalies → score candidates
2. AstroNet CNN classifier → CANNOT PROCESS (requires phase-folded input)
3. ExoMiner → CANNOT PROCESS (requires TCE from pipeline)
4. BLS (Box Least Squares) → can attempt single-transit but optimized for periodic

**3c: Recovery Analysis**

Metrics:
- Detection rate vs transit depth (recovery curve)
- Detection rate vs transit duration
- Detection rate vs SNR
- False positive rate (detections in light curves with NO injection)
- ROC curve for single-transit detection

**3d: Validation Against Known Monotransits**

Cross-reference results with:
- Osborn et al. (2016) monotransit catalog
- Gill et al. (2020) TESS monotransit candidates
- TESS single-transit objects of interest

### Success Criteria
- >50% recovery for transits with depth >500 ppm and SNR >7
- >30% recovery for transits with depth >200 ppm
- <10% false positive rate
- Classifiers achieve 0% (cannot attempt)
- Recovery rate follows expected relationship with depth and SNR

### This Experiment Is Critical Because
This is the headline result that makes the paper impactful. If classification systems can't even attempt single-transit detection, and we can do it with reasonable sensitivity, that's a genuine new capability the field has never had from ML.

---

## 5. Experiment 4: Follow-Up Prioritization on TESS Candidates

### Question
Does our uncertainty-ranked scoring produce a practically useful candidate catalog for astronomers planning follow-up observations?

### Hypothesis
Our confidence ranking correlates with actual candidate reliability, and uncertainty decomposition provides actionable information for follow-up prioritization.

### Protocol

**4a: Catalog Generation**

1. Train EXOVEIL on Kepler DR25 (full training set)
2. Transfer learn to TESS data
3. Apply to all TESS unconfirmed candidates (~7,800)
4. For each candidate, record:
   - Anomaly score
   - Aleatoric uncertainty
   - Epistemic uncertainty
   - Combined confidence score
   - Predicted transit depth and duration

**4b: Retrospective Validation**

For candidates that were subsequently confirmed or rejected between catalog creation and paper submission:
- Compute Spearman correlation between our ranking and actual outcome
- Precision@K: Of our top-K candidates, how many were subsequently confirmed?
- Compare with ExoMiner++ disposition

**4c: Catalog Contents**

Public release format (CSV):
```
TIC_ID, sector, confidence_score, aleatoric_unc, epistemic_unc, 
predicted_depth_ppm, predicted_duration_hrs, disposition_recommendation,
uncertainty_category (confident/data_limited/model_uncertain/novel)
```

Uncertainty categories:
- **Confident:** Low aleatoric, low epistemic → likely real planet
- **Data Limited:** High aleatoric, low epistemic → noisy data, needs better photometry
- **Model Uncertain:** Low aleatoric, high epistemic → unusual signal, needs expert review
- **Novel:** High aleatoric, high epistemic → truly ambiguous, potentially interesting

### Success Criteria
- Spearman correlation > 0.3 with actual outcomes
- Precision@100 > 50% (at least half of top-100 are real)
- Uncertainty categories are informative (different distributions of confirmed/rejected in each)

---

## 6. Experiment 5: Ablation Study

### Question
Does each component of EXOVEIL contribute meaningfully to performance?

### Protocol

Each ablation: 5 random seeds, same training protocol, evaluated on Kepler DR25 test set.

| # | Ablation | What Changes | Tests |
|---|----------|-------------|-------|
| A1 | **Pure Transformer** | Replace all Mamba layers with self-attention | Mamba vs Transformer |
| A2 | **Pure Mamba** | Remove attention layers | Attention contribution |
| A3 | **No detrending module** | Remove detrending, feed raw preprocessed data | Detrending value |
| A4 | **Single-scale** | Remove multi-scale, use single resolution Mamba | Multi-scale value |
| A5 | **Point prediction only** | Remove variance head, use MSE loss | Aleatoric UQ value |
| A6 | **No MC Dropout** | Single forward pass at inference | Epistemic UQ value |
| A7 | **Classification framing** | Same architecture, supervised classification loss | Paradigm question: prediction vs classification |
| A8 | **No transit shape matching** | Raw residual magnitude only | Shape matching value |

**Critical ablation: A7 (Classification vs World Model)**
- Same Mamba-Transformer architecture
- Classification: sigmoid output, binary cross-entropy loss, labeled data only
- World model: next-step prediction, Gaussian NLL loss, labeled + unlabeled data
- If world model wins: paradigm claim supported
- If classification wins: architecture is the contribution, not paradigm (still publishable but weaker)

### Metrics for All Ablations
- AUC-ROC, F1, AP (detection performance)
- ECE (calibration quality, where applicable)
- Single-transit recovery rate at depth=500 ppm (for world-model ablations)

### Reporting
- Table with mean ± std across 5 seeds for each metric
- Wilcoxon signed-rank test for each ablation vs full model
- Bold the winning configuration per metric

---

## 7. Experiment 6: Anomaly Taxonomy (Bonus)

### Question
Does the world model learn a meaningful representation of stellar behavior that goes beyond transit detection?

### Protocol

1. Collect all detected anomalies from the test set (true transits + false positives)
2. Extract the residual pattern for each anomaly (±200 points around peak)
3. Embed residual patterns using the world model's internal representations
4. Apply clustering (UMAP for visualization, K-means for quantitative analysis)
5. Label clusters by dominant anomaly type:
   - Transits (confirmed planets)
   - Eclipsing binaries
   - Stellar flares
   - Instrumental artifacts
   - Starspot crossings
   - Unknown/novel

### Success Criteria
- Visually distinct clusters in UMAP space
- ≥70% cluster purity for major categories
- Qualitative inspection of "novel" cluster reveals interesting objects

### Value
- Demonstrates the world model understands stellar behavior, not just transit shapes
- Potential for a follow-up paper on automated anomaly classification
- Makes the paper stronger by showing broader utility

---

## 8. Compute Budget

| Experiment | GPU Hours | Priority |
|------------|----------|----------|
| Exp 1: Benchmark (5 seeds × 3 models) | 15-30 | Must-have |
| Exp 2: UQ analysis (MC Dropout inference) | 2-5 | Must-have |
| Exp 3: Single-transit (injection + detection) | 5-10 | Must-have |
| Exp 4: TESS catalog generation | 3-5 | Should-have |
| Exp 5: Ablation (8 ablations × 5 seeds) | 40-80 | Must-have |
| Exp 6: Anomaly taxonomy | 2-3 | Nice-to-have |
| Hyperparameter search | 50-100 | Must-have |
| **Total** | **~120-230** | |

---

## 9. Figures for Paper

| Figure # | Content | Experiment |
|----------|---------|------------|
| Fig 1 | Architecture diagram (EXOVEIL pipeline) | N/A |
| Fig 2 | Example light curves: raw, predicted, residual, detected transit | Exp 1 |
| Fig 3 | ROC curves: EXOVEIL vs all baselines | Exp 1 |
| Fig 4 | Precision-Recall curves | Exp 1 |
| Fig 5 | Reliability diagrams: EXOVEIL UQ vs ExoNet TS vs uncalibrated | Exp 2 |
| Fig 6 | Scatter plot: aleatoric vs epistemic uncertainty | Exp 2 |
| Fig 7 | Selective prediction curves: accuracy vs coverage | Exp 2 |
| Fig 8 | Single-transit recovery curve: detection rate vs depth | Exp 3 |
| Fig 9 | Example single-transit detection: light curve, prediction, residual | Exp 3 |
| Fig 10 | Ablation study bar chart | Exp 5 |
| Fig 11 | UMAP anomaly taxonomy clusters | Exp 6 |
| Fig 12 | TESS candidate ranking distribution | Exp 4 |

---

## 10. Tables for Paper

| Table # | Content | Experiment |
|---------|---------|------------|
| Table 1 | Benchmark comparison: all models × all metrics | Exp 1 |
| Table 2 | Calibration metrics: ECE, MCE, Brier score | Exp 2 |
| Table 3 | Single-transit recovery rates at different depth thresholds | Exp 3 |
| Table 4 | Ablation study: full results with significance tests | Exp 5 |
| Table 5 | TESS catalog summary statistics | Exp 4 |
| Table 6 | Model hyperparameters and training details | N/A |
| Table 7 | Dataset statistics | N/A |

---

## 11. Reproducibility Checklist

- [ ] All random seeds logged and reported
- [ ] Exact data splits saved and versioned
- [ ] All hyperparameters in config files (YAML)
- [ ] Training code deterministic (PyTorch deterministic mode)
- [ ] Model checkpoints saved for best validation performance
- [ ] All evaluation code in scripts (not notebooks)
- [ ] Requirements.txt with pinned versions
- [ ] README with reproduction instructions
- [ ] Code + data publicly released with paper (GitHub + Zenodo)

---

*This document defines what we measure and how. Every experiment has a clear question, protocol, and success criterion. No experiment is run "to see what happens."*

*Last updated: 2026-05-21*
