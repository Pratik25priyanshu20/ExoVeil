# EXOVEIL

**Detecting single-transit exoplanets through learned stellar behaviour.**

Every existing ML transit detection system — ExoMiner, AstroNet, RAVEN — requires phase-folded input. If a planet transits only once, they cannot detect it. EXOVEIL can.

We train a Transformer world model to predict what a star's brightness *should* look like. Transits appear as systematic dips in the prediction residuals. A matched-filter detector with variance weighting extracts these signals, and a learned classifier separates real planets from false positives.

---

## Key Results

| Result | Number |
|--------|--------|
| **New Kepler candidates** | 179 signals not in DR25 TCE catalogue (46 monotransits) |
| **TESS LOPS2 recovery** | 47/47 confirmed planets (100%, zero-shot transfer) |
| **PLATO cadence detection** | 100 ppm at 25-sec cadence |
| **Single-transit recovery** | 32% at 1000 ppm (all other systems: 0%) |
| **Classification AUC** | 0.938 on Kepler DR25 (flux-only input) |
| **Conformal coverage** | 95.9% (first in transit detection) |

---

## Quick Start

```bash
pip install exoveil
```

```python
from exoveil import ExoVeil

# Load pretrained model (downloads 13 MB on first run)
model = ExoVeil.from_pretrained()

# Detect transits in any Kepler star
results = model.detect("KIC 11812062")

# Works with TESS too (zero-shot transfer)
results = model.detect("TIC 1167538")

# Or pass your own data
results = model.detect_from_array(time, flux)

# Visualize
model.plot("KIC 11812062")
```

Each detection includes SNR, estimated depth, and an uncertainty category (confident / data-limited / model-uncertain / ambiguous).

---

## How It Works

```
Light Curve  -->  World Model  -->  Predicted Flux
                                         |
                     Actual Flux - Predicted Flux = Residual
                                         |
                                  Matched Filter  -->  Transit Events
                                         |
                                    XGBoost  -->  Planet vs False Positive
                                         |
                              Conformal Prediction  -->  Ranked Candidates
```

1. **World model** (Transformer, 3.2M params) learns normal stellar behaviour from 16,499 Kepler stars using transit-masked self-supervised learning
2. **Matched filter** with variance weighting extracts transit-shaped dips from residuals at multiple durations
3. **XGBoost classifier** separates genuine planets from eclipsing binaries using 21 diagnostic features
4. **Conformal prediction** provides formal 95% coverage guarantees on candidate rankings

---

## Candidate Catalogue

The blind search of 3,737 Kepler stars produced 179 new transit-like signals after vetting. The top monotransit candidates:

| KIC ID | SNR | Depth (ppm) | Duration (hrs) | Stellar Teff (K) |
|--------|-----|-------------|----------------|-------------------|
| 11706231 | 31.2 | 231 | 12.5 | 3274 |
| 10450536 | 29.9 | 2213 | 12.5 | 6544 |
| 11551430 | 28.7 | 467 | 6.5 | 5648 |
| 12406908 | 20.1 | 532 | 12.5 | 4582 |
| 10274993 | 18.4 | 239 | 2.5 | 4324 |

Full catalogue: [`results/final_tier1_clean.csv`](results/final_tier1_clean.csv) (Tier 1) and [`results/final_all_clean.csv`](results/final_all_clean.csv) (all candidates).

These are candidates, not confirmed planets. Follow-up observations (radial velocity, centroid analysis) are needed for confirmation.

---

## Cross-Mission Transfer

EXOVEIL is trained on Kepler data only. Applied to TESS without retraining:

- **47/47 confirmed TESS planets recovered** in the PLATO LOPS2 field
- Detects long-period planets (TOI-4562 b, P=225d) and shallow transits (GJ 238 b, 160 ppm)
- At PLATO's 25-second cadence, detection reaches **100 ppm** — approaching Earth-analog depth (84 ppm)

The world model learns stellar physics, not instrument-specific patterns.

---

## Paper

**"EXOVEIL: Detecting Single-Transit Exoplanets Through Learned Stellar Behaviour"**

Priyanshu, P. (2026). arXiv: *coming soon*

---

## Project Structure

```
exoveil/               # pip package
  __init__.py          # ExoVeil class
  core.py              # Main API: detect(), plot(), from_pretrained()
  model.py             # TransformerWorldModel
  detect.py            # Matched filter detection
  download.py          # Direct MAST download (Kepler + TESS)

paper/                 # A&A format paper
  exoveil.tex
  refs.bib
  figures/

results/               # Blind search candidate catalogues
  final_tier1_clean.csv
  final_all_clean.csv

notebooks/
  exoveil_demo.ipynb   # Try it yourself (runs on CPU)
```

---

## Citation

```bibtex
@article{priyanshu2026exoveil,
    title={EXOVEIL: Detecting Single-Transit Exoplanets Through Learned Stellar Behaviour},
    author={Priyanshu, Pratik},
    journal={arXiv preprint},
    year={2026}
}
```

---

## License

MIT

---

## Contact

Pratik Priyanshu — pratikpriyanshu12345@gmail.com

SRH Hochschule, Heidelberg, Germany
