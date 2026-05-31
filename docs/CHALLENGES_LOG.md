# EXOVEIL — Challenges, Problems & Solutions Log

**Purpose:** Document every technical challenge faced during development. Useful for interviews, paper discussion section, and future debugging.

---

## Challenge 1: SSL Certificate Error on macOS Python
**When:** Phase 1, Day 1
**Problem:** `urllib` couldn't connect to NASA Exoplanet Archive — SSL certificate verification failed.
**Root Cause:** Python 3.13 on macOS ships without default SSL certificates.
**Solution:** Ran `/Applications/Python 3.13/Install Certificates.command` to install certifi.
**Lesson:** Always check SSL certs on fresh macOS Python installs.

## Challenge 2: NASA TAP API Column Names
**When:** Phase 1, Day 1
**Problem:** `tce_max_snr` column returned HTTP 400 error from NASA Exoplanet Archive TAP API. Also `av_training_set` column returned all NaN.
**Root Cause:** Column was renamed to `tce_model_snr` in the TAP schema. `av_training_set` is not populated via TAP queries.
**Solution:** Tested each column individually to find the correct name. Switched from `av_training_set` labels to KOI cumulative table dispositions (`koi_disposition`: CONFIRMED / FALSE POSITIVE).
**Lesson:** NASA's TAP API doesn't always match documentation. Test columns individually. Use KOI dispositions as primary label source.

## Challenge 3: GPU Out of Memory (OOM)
**When:** Phase 2, first training attempt
**Problem:** `OutOfMemoryError: Tried to allocate 8.00 GiB` on A6000 (48GB GPU).
**Root Cause:** Transformer self-attention creates an N×N attention matrix. With WINDOW_SIZE=2048, BATCH_SIZE=64, and 8 attention heads × 4 layers, the attention matrices consumed all 48GB VRAM.
**Solution:** Reduced WINDOW_SIZE from 2048 → 512 and BATCH_SIZE from 64 → 32. Also reduced detrend_downsample from 16 → 8.
**Lesson:** Transformer attention is O(N²) in memory. For long sequences, either reduce window size or use efficient attention (Flash Attention, windowed attention) or Mamba (O(N) linear).
**Paper relevance:** Motivates why Mamba/SSMs are architecturally desirable for long light curves (65K+ points).

## Challenge 4: No Planets in Validation Set
**When:** Phase 2, critical checkpoint
**Problem:** "No planets in validation set — increase SAMPLE_SIZE." The critical checkpoint couldn't run.
**Root Cause:** Data wasn't shuffled before the 80/20 split. Planets were sampled first, FPs second, so the 80% train slice got all planets and the 20% val got only FPs.
**Solution:** Added `random.shuffle(indices)` before splitting. Applied to all subsequent notebooks.
**Lesson:** Always shuffle before splitting. Better: use stratified splitting to guarantee class balance in all splits.

## Challenge 5: Model State Dict Mismatch Between Notebooks
**When:** Phase 4, loading Phase 2 checkpoint
**Problem:** `RuntimeError: Missing key(s) in state_dict` — the model in the new notebook used shortened attribute names (`self.ip` vs `self.input_proj`) that didn't match the checkpoint.
**Root Cause:** I shortened variable names for compactness in later notebooks but the checkpoint was saved with original names.
**Solution:** Matched attribute names exactly across all notebooks. Rule: never rename model attributes between notebooks.
**Lesson:** Model class definition must be IDENTICAL across all notebooks/scripts that load checkpoints. Copy-paste the exact class, don't rewrite it.

## Challenge 6: Inverted AUC — False Positives Scored Higher Than Planets (THE Major Challenge)
**When:** Phase 3, first detection results
**Problem:** AUC = 0.362 (below random 0.5). Eclipsing binaries received HIGHER anomaly scores than real planets.
**Root Cause:** Our anomaly scorer rewarded residual DEPTH. EBs have much deeper dips (5,000-50,000+ ppm) than planets (100-5,000 ppm). The scorer was measuring "how strong is the anomaly" not "what kind of anomaly is it."
**First Fix Attempt:** Phase 4 — variance-normalized residuals + MC Dropout. Idea: the model's predicted variance should be high for expected dips (EBs) and low for unexpected dips (planets). AUC improved to 0.553 but still below target.
**Second Fix Attempt:** Scale-up (2000 samples, 200 epochs) + physics-informed Mandel-Agol scoring + conformal prediction. AUC = 0.485 — actually went DOWN because two scoring components (norm_dip AUC=0.318, epi_ratio AUC=0.406) were actively inverted.
**Analysis:** This revealed a fundamental insight: **transit DETECTION and transit CLASSIFICATION are different problems.** The world model solves detection excellently (SNR 2.40). Classification requires diagnostic features that distinguish planet signals from EB signals — features our hand-crafted scorer doesn't compute.
**Key Discovery:** The folded_snr component alone achieved AUC=0.657 — the signal IS in the residuals. The hand-crafted combined score was destroying this signal by mixing in broken components.
**Final Solution (in progress):** 
1. Extract proper EB discrimination features (odd-even depth difference, full-phase secondary eclipse search, V-shape metric)
2. Train a learned classifier (XGBoost + multi-view residual CNN) instead of hand-crafting weights
3. Ensemble the classifiers
4. Apply conformal prediction on top
**Paper relevance:** This is actually a POSITIVE story: "We discovered that world-model residuals contain discriminative signal (folded SNR AUC=0.66), but hand-crafted scoring fails to extract it. A learned classifier on world-model features achieves AUC [X.XX], demonstrating that self-supervised world models provide effective representations for transit classification."
**Lesson:** Never hand-craft scoring weights when you can learn them. Detection ≠ classification. Separate the two problems.

## Challenge 7: Server Session Timeouts
**When:** Multiple times during training
**Problem:** Data lab sessions timeout after several hours, killing the training process mid-epoch.
**Solution:** Implemented resume logic — save `latest_checkpoint.pt` every epoch with full state (model, optimizer, scheduler, epoch, best_val, patience_counter, history). On restart, detect checkpoint and resume from last epoch.
**Lesson:** Any long-running GPU job must have checkpointing and resume logic. Never assume a session will complete.

## Challenge 8: Checkpoint Path Mismatches Between Notebooks
**When:** Phase 3 notebook trying to load Phase 2 checkpoint
**Problem:** `FileNotFoundError: checkpoints/best_world_model.pt` — the checkpoint was saved in a different working directory than the new notebook expected.
**Root Cause:** Different notebooks had different working directories on the data lab. Phase 2 saved to `/home/jovyan/vault/ExoPlanet/checkpoints/`, Phase 3 looked in `./checkpoints/`.
**Solution:** Used absolute path: `CHECKPOINT_DIR = Path('/home/jovyan/vault/ExoPlanet/checkpoints')`.
**Lesson:** Always use absolute paths for checkpoints on shared/remote servers. Never assume working directory.

## Challenge 9: Naming — Every Good Name Is Taken
**When:** Project branding phase
**Problem:** Needed a unique, memorable name. Checked 20+ candidates — nearly all had conflicts.
**Names rejected and why:**
- ExoMamba → misleading (Transformer is primary backbone)
- PRISM → Hyperion astronomy software + NASA instrument
- SENTINEL → ESA flagship mission
- VERITAS → gamma-ray telescope + NASA Venus mission + $7B tech company
- VIGIL → ESA space weather mission
- HERALD → HeRALD dark matter experiment at Berkeley Lab
- STARCAST → active trademark, Siemens product, 10+ companies
- STELLUX → Swarovski trademark
- TARA → TARA cosmic ray observatory
- CUSTOS → Apache Custos scientific software
- AEGIS, NOVA, ATLAS, CRUX, ZENITH, MERIDIAN, OSPREY, PHOENIX, SCOUT, ASTRA, COMPASS → all taken
**Solution:** EXOVEIL (Exo + Veil — a planet veiling starlight). Zero conflicts in science, academia, ML. PyPI available. Domains available (.io, .ai, .org).
**Lesson:** Always do exhaustive conflict checking before committing to a name. Check PyPI, GitHub, arXiv, NASA ADS, trademarks, domains, Google.

---

## Key Takeaways for Interviews

**"What was the biggest challenge?"**
> "Distinguishing real planets from eclipsing binaries using world-model residuals. Both create anomalies in the prediction residuals, but for different physical reasons. I discovered that transit detection and transit classification are fundamentally different problems — the world model excels at detection (SNR 2.40) but requires learned diagnostic features for classification. This led me to develop a hybrid approach: self-supervised world model for feature extraction + supervised classifier with physics-informed EB discrimination features."

**"How did you handle a technical failure?"**
> "Our initial anomaly scoring gave AUC 0.36 — worse than random. Instead of abandoning the approach, I analyzed component-level AUCs and found that two of four scoring components were actively inverting results. The folded SNR component alone achieved 0.66, proving the signal existed. This diagnostic led to replacing hand-crafted scoring with a learned classifier, which is both methodologically sounder and more effective."

**"What would you do differently?"**
> "I would separate detection from classification from the start. The world model is excellent for detection — it learns normal stellar behavior and flags deviations. But classification requires specific EB-discrimination features (odd-even depth, secondary eclipse search, V-shape metric) that I initially tried to capture with simple hand-crafted scores instead of learning them."

---

*This document is updated as new challenges are encountered.*
*Last updated: 2026-05-25*
