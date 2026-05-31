# EXOVEIL — ATTACK PLAN

**One document. The complete battle plan. Follow this in order.**

---

## THE FOUNDATION: Performance First

Nothing matters if the system doesn't work. Every contact, conference, package, and career move depends on one thing: **strong, demonstrable results.**

### Performance Targets (Must Hit Before Anything Else)

| Metric | Minimum | Target | Stretch |
|--------|---------|--------|---------|
| AUC-ROC (Kepler DR25) | >0.80 | >0.88 | >0.93 |
| Precision | >0.70 | >0.80 | >0.90 |
| Recall | >0.80 | >0.90 | >0.95 |
| F1 | >0.75 | >0.85 | >0.92 |
| Single-transit recovery (>500ppm) | >30% | >50% | >70% |
| Single-transit recovery (>1000ppm) | >50% | >70% | >90% |
| Conformal coverage | 95% (guaranteed by math) | 95% | 95% |

**Current:** AUC=0.55 (scale-up running, expecting significant improvement)

**If we can't hit minimum targets:** We pivot — add classification head on top of world model features, hybrid approach. The paradigm and UQ contributions still stand.

---

## PHASE 1: MAKE IT WORK (Now → July 2026)

### Step 1.1: Scale-Up Results (Running Now)
- 2000 samples, 200 epochs, proper splits
- Physics-informed Mandel-Agol scoring
- Conformal prediction with decomposed UQ
- Active learning ranking
- **Expected completion:** Today/tomorrow (3-5 hrs GPU)
- **Decision point:** If AUC >0.75 → proceed. If AUC <0.65 → diagnose and fix.

### Step 1.2: Fix What's Broken (1-3 days)
Based on scale-up results, iterate on:
- Scoring weights (if physics-informed doesn't help enough)
- Model architecture (more layers, different dropout)
- Data scale (go to 5K or full 30K if needed)
- Hybrid approach (world model features → classifier) as fallback

### Step 1.3: Single-Transit Experiment (2 days)
- Build injection-recovery framework
- Inject Mandel-Agol transits at various depths into real TESS light curves
- Show we detect them; show classifiers get 0%
- **This is the HEADLINE result.** The one thing no other system can do.
- Focus on PLATO-relevant regime: shallow (80-500 ppm), long-period

### Step 1.4: StreamDetector (1 day)
- Reframe inference as streaming mode
- Demo: process flux point-by-point, alert on transit
- Benchmark: latency per data point
- **First ever real-time ML transit detection**

### Step 1.5: Auto Parameters + TTV (1 day)
- Extract transit params from world-model residuals
- Detect TTVs from timing offsets
- Free byproducts, minimal extra code

### Step 1.6: Mamba Ablation (2 days)
- Implement Mamba backbone
- Compare: Transformer vs Mamba vs Hybrid
- If Mamba works on full 65K sequences → single-transit on unfolded data
- If Mamba install fails → report Transformer results, mention Mamba as future work

### Step 1.7: Ablation Study (2-3 days)
- 8 configurations × 3 seeds
- With/without: physics scoring, detrending, UQ, multi-scale
- Classification vs world-model paradigm comparison
- Statistical significance tests

**Phase 1 Total: ~2-3 weeks**

---

## PHASE 2: PUBLISH (July 2026)

### Step 2.1: Write Paper (3-5 days)
Structure:
1. **Abstract** — world model paradigm, physics-informed, conformal UQ, single-transit, streaming
2. **Introduction** — problem, gaps, our approach
3. **Related Work** — ExoMiner, AstroNet, ExoNet, RAVEN, ASTROMER, Muthukrishna et al.
4. **Methods** — world model, physics-informed scoring, conformal UQ, active learning, StreamDetector
5. **Experiments** — benchmark, single-transit, UQ analysis, ablation, streaming demo
6. **Results** — tables, figures, analysis
7. **Discussion** — PLATO implications, limitations, future work
8. **Conclusion**

### Step 2.2: Generate Figures (1 day)
- Architecture diagram
- ROC/PR curves with baselines
- Single-transit recovery curves (THE figure)
- Uncertainty decomposition scatter
- Conformal reliability diagram
- Streaming detection demo
- Physics-informed verification examples
- Folded residuals: planet vs EB
- Ablation bar chart

### Step 2.3: Submit (1 day)
- **arXiv** — same day as paper is ready. Establishes priority.
- **MNRAS or A&A** — simultaneously (A&A preferred by European PLATO community)
- **NeurIPS ML4PS** — if September deadline allows, submit workshop version

---

## PHASE 3: BE SEEN (August → October 2026)

### Step 3.1: Contact Researchers (Week 1 after arXiv)
Email template:
```
Subject: World-model transit detection with conformal guarantees — relevant to [their work]

Dear Dr. [Name],

I read your paper "[specific paper]" with great interest, particularly [specific detail].

I recently published EXOVEIL (arXiv:XXXX.XXXXX), which introduces world-model-based 
transit detection with physics-informed verification and conformal uncertainty guarantees. 
Our system can detect single-transit events — relevant for PLATO's Earth-analog targets.

Key results: [1-2 bullet points with numbers]

I'm pursuing a PhD in this area and would welcome the opportunity to discuss potential 
collaboration or research opportunities in your group.

Paper: [arXiv link]
Code: [GitHub link]

Best regards,
Pratik Priyanshu
SRH Hochschule Heidelberg
```

Priority contacts:
1. David Armstrong (Warwick) — RAVEN author, ML transit detection
2. Juan Cabrera (DLR Berlin) — PLATO transit detection lead
3. Maximilian Günther (ESA) — PLATO Project Scientist
4. Thomas Henning (MPIA Heidelberg) — in person, attend seminar

### Step 3.2: Conferences
- **EAS 2026 Lausanne** (Jun 29 - Jul 3) — attend even without talk. Meet PLATO team.
- **Sagan Workshop** (Jul 20-24, Caltech) — free, hybrid. Register now.
- **ESO Workshop** (Nov 2-6, Garching) — submit abstract
- **NeurIPS ML4PS** (Dec 2026) — submit paper

### Step 3.3: Visit Institutions
- **MPIA Heidelberg** — attend seminars (you're 20 min away)
- **DLR Berlin** — email Cabrera, request visit (3hr train)
- **ESA/ESTEC** — if Günther responds positively

---

## PHASE 4: BE USEFUL (October → December 2026)

### Step 4.1: Release Package
```
pip install exoveil
```
- Pre-trained models bundled
- lightkurve bridge: `exoveil.detect(lightkurve_object)`
- 3-line demo in README
- Half a day of work

### Step 4.2: Process PLATO Field Data
- Download TESS data for PLATO's LOPS2 field (the exact stars PLATO will observe)
- Run EXOVEIL on it
- Release results as "EXOVEIL PLATO-field preview catalog"
- **This directly demonstrates PLATO readiness**

### Step 4.3: Release Catalog
- Uncertainty-ranked TESS candidates
- CSV with: KepID, score, aleatoric_unc, epistemic_unc, category, physics_verified
- Upload to Zenodo (DOI, citeable)

### Step 4.4: Web Demo
- Streamlit app: paste star ID → full analysis
- Host on Hugging Face Spaces (free)
- Share on Twitter/Bluesky

---

## PHASE 5: GET INSIDE (January 2027+)

### Step 5.1: Apply for Positions
By this point you have: published paper, public package, catalog, conference talks, researcher contacts.

| Position | Where | Why |
|----------|-------|-----|
| PhD | DLR Berlin (with Cabrera/Rauer) | PLATO transit detection, direct pipeline access |
| PhD | Warwick (with Armstrong/Pollacco) | RAVEN team, PLATO co-PI group |
| PhD | IMPRS Heidelberg | Close to home, strong astro program |
| ESA Research Fellowship | ESTEC, Netherlands | Direct ESA employment |
| ESA Graduate Trainee | ESTEC/ESAC | Entry-level ESA path |
| PhD | Geneva (with Bouchy) | PLATO follow-up programs |

### Step 5.2: Build INTO the Pipeline
- Once inside an institution, propose EXOVEIL as a PLATO pipeline component
- Collaborate with Cabrera's DST team — complementary approaches
- EXOVEIL handles what DST can't (single transits, uncertainty)
- DST handles what EXOVEIL can't (classical matched-filter at scale)

---

## THE PITCH (Memorize This)

**To astronomers:**
> "EXOVEIL is a world-model-based transit detection system that learns what a star should look like and flags unexpected dips. Unlike classifiers, it can detect single transits from long-period planets, provides formal 95% confidence guarantees via conformal prediction, and verifies candidates using Mandel-Agol transit physics."

**To ML researchers:**
> "We reframe transit detection from classification to prediction-based anomaly detection, combining physics-informed scoring with the first application of conformal prediction with decomposed uncertainty to scientific anomaly detection."

**To PLATO/ESA:**
> "PLATO needs to find Earth-analogs: 80 ppm depth, 365-day period, maybe 2 transits in the observation window. ExoMiner can't do that — it needs many folded transits. EXOVEIL can detect individual transits without phase-folding, with formal uncertainty guarantees."

---

## TIMELINE SUMMARY

```
May-Jun 2026:   MAKE IT WORK — scale-up, experiments, all enhancements
Jul 2026:       PUBLISH — write paper, arXiv, submit to MNRAS/A&A
Jul-Oct 2026:   BE SEEN — contacts, EAS Lausanne, Sagan Workshop, visits
Oct-Dec 2026:   BE USEFUL — package, catalog, PLATO-field preview, web demo
Jan 2027+:      GET INSIDE — PhD/postdoc applications, build into pipeline
```

---

## SUCCESS CRITERIA

We know the plan worked when:
- [ ] Paper on arXiv with AUC >0.85
- [ ] Single-transit detection demonstrated
- [ ] pip install exoveil works
- [ ] At least 2 researchers from PLATO community respond to emails
- [ ] Presented at 1+ conference
- [ ] PhD offer from a PLATO-affiliated institution
- [ ] EXOVEIL cited by at least 1 other paper within 12 months

---

*This plan is the north star. Everything we do serves this plan. If an action doesn't move us toward these goals, we don't do it.*

*Last updated: 2026-05-23*
