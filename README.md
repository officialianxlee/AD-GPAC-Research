# AD-GPAC Research

[![DOI](https://zenodo.org/badge/1073300348.svg)](https://doi.org/10.5281/zenodo.20506243)

Code and reproducible analysis pipeline for:

> **Classification of Alzheimer's Disease Using EEG-Based Phase–Amplitude Cross-Frequency Coupling**  
> Ian X. Lee, Victor Mitea, Adam Gravitis, Efe Tascigolu, and Berj L. Bardakjian  
> *IEEE Transactions on Neural Systems and Rehabilitation Engineering (under revision)*

---

## Overview

This repository implements a deterministic **Global Phase–Amplitude Coupling (GPAC)** feature-extraction and nested cross-validation pipeline for eyes-closed resting-state scalp EEG from the public [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) dataset (65 AD + HC subjects: 36 AD, 29 HC; 63 development subjects [35 AD, 28 HC] and two held-out subjects [`sub-014`, `sub-038`] never used for fitting or ranking).

- **Preprocessing:** Raw 19-channel (10–20, 500 Hz) recordings are bandpass-filtered (0.5–45 Hz) and notch-filtered (50 Hz) with zero-phase linear-phase FIR filters in MNE-Python, re-referenced to the common average, and segmented into non-overlapping 20-s windows (2-s edge buffers).
- **Per-channel PAC to GPAC:** Instantaneous phase and amplitude are extracted with a complex Morlet continuous wavelet transform (PyWavelets `cmor5-0.8125`, 30 frequencies per canonical band: $\delta$, $\theta$, $\alpha$, $\beta$, $\gamma$). The **Tort algorithm** (18 phase bins) computes $30\times30$ per-channel **PAC** matrices across all nine lower-to-higher band pairs. Averaging across all 19 channels produces global GPAC matrices, which are pooled into uniform $6\times6$ blocks (mean and SD) and aggregated across windows by subject median into 648 features per subject.
- **Nested LOSO Evaluation:** Under fully nested leave-one-subject-out (LOSO) cross-validation on the 63 development subjects—with impurity-based (MDI) feature ranking, top-$k$ feature count ($k \in \{20,\dots,30\}$), tree depth ($2$–$8$), and Youden-$J$ decision threshold fitted strictly inside each training split—the Random Forest achieves a pooled AUC of **0.827** (95% CI `0.710–0.936`; ten-seed mean **0.821 ± 0.013**). By contrast, ranking features on all 63 subjects and picking the best of those 77 configurations on the same five folds yields an optimistic apparent AUC of **0.949** (**0.896** when nested on those five folds).
- **Group-Level Marker:** Across 18 exploratory Mann–Whitney U tests with Holm family-wise error control, elevated Delta–Alpha GPAC strength ($r = 0.706$, $p_{\mathrm{Holm}} = 3.2\times10^{-5}$) and variability ($r = 0.463$, $p_{\mathrm{Holm}} = 0.029$) survive correction and band-power/demographic adjustment, but do not survive time-shifted surrogate normalization ($p = 0.266$), identifying Delta–Alpha GPAC as a reproducible group-level marker rather than evidence of phase-locked coupling.

---

## Repository Structure

```text
AD-GPAC-Research/
|-- gpac/                                 # Core reusable Python package
|   |-- config.py                         # Paths (env-overridable), cohort splits, grids, seeds
|   |-- data.py                           # Feature loading, 63-subject cohort split, aggregation
|   |-- preprocessing.py                  # Zero-phase FIR filtering, re-referencing, filter response
|   |-- features.py                       # Complex Morlet CWT, Tort algorithm (PAC -> GPAC), 6x6 pooling
|   |-- matched_bandwidth.py              # Matched-bandwidth amplitude filters & time-shifted surrogates
|   |-- band_power.py                     # Per-channel Welch relative band power covariates
|   |-- metrics.py                        # Pooled AUC, stratified bootstrap CIs, nested Youden-J metrics
|   |-- models.py                         # Nested LOSO search, fixed-depth pipeline, classifier comparison
|   `-- stats.py                          # Mann-Whitney U, rank-biserial r, Holm/BH, adjusted ORs
|-- scripts/                              # Self-contained CLI scripts to reproduce every analysis
|   |-- preprocess.py                     # Raw BIDS .set -> filtered .fif (average or linked-ear ref.)
|   |-- extract_gpac.py                   # Preprocessed .fif -> 648-feature per-window GPAC CSVs
|   |-- extract_matched_bandwidth.py      # Matched-bandwidth PAC, surrogate-normalized Z, PAC variants
|   |-- extract_band_power.py             # Per-channel relative band power on GPAC windows
|   |-- run_search.py                     # 77-config nested LOSO, apparent/nested 5-fold, hold-out, seeds
|   |-- run_fixed_depth.py                # Fixed-depth (3) nested LOSO on primary & matched-bandwidth features
|   |-- run_classifiers.py                # RF vs SVM, LR, k-NN, tuned XGBoost, DT & RF depth sweep
|   |-- run_group_stats.py                # Table I (18 tests), sex/age & band-power ORs, surrogate test
|   |-- run_sensitivity.py                # Drop-pair, band-pair share, aggregation, window count, reference, PAC params
|   `-- make_figures.py                   # Pipeline diagram and FIR filter magnitude/phase response figures
|-- tests/
|   |-- test_reproduction.py              # Exact reproduction checks against stored reference values
|   `-- reference_values.json             # Reference metrics for exact reproduction checks
|-- gpac_features.zip                     # Precomputed per-subject window-level GPAC CSVs (unzip to gpac_features/)
|-- requirements.txt                      # Exact Python package versions
`-- README.md
```

---

## Setup

### 1. Environment
All analyses were executed in **Python 3.11.7**. Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Data
- **Fast start (modeling, statistics, sensitivity checks):** Unzip the included feature archive into `gpac_features/` at the repository root:
  ```bash
  unzip gpac_features.zip
  ```
  Each `sub-XXX_gpac_features.csv` contains one row per clean 20-s window (`Subject`, `Label`, `File`, `FS_Hz`, `WinIdx`, `StartSec`, `EndSec`, followed by 648 `{Pair}_{Mean|SD}_{0..35}` columns).
- **Full end-to-end extraction from raw EEG:** Download the BIDS release of [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) into `ONraw/` (or set `GPAC_RAW_DIR`). Preprocessed `.fif` files are also archived on [Google Drive](https://drive.google.com/drive/folders/1IQKDFJrElVlAd5baIvIMuYKK8tdIkDeZ?usp=sharing) and default to `ONpreprocessed_eeg/` (`GPAC_FIF_DIR`).

All folder paths are configurable via environment variables (`GPAC_RAW_DIR`, `GPAC_FIF_DIR`, `GPAC_FEATURE_DIR`, `GPAC_MB_DIR`, `GPAC_RESULTS_DIR`); see `gpac/config.py`.

---

## Reproducing the Analyses

Every script supports `--quick` (seed 42 / subset check) and full execution modes, writing structured JSON outputs to `results/`:

```bash
# 1. End-to-end preprocessing & feature extraction (optional if using gpac_features.zip)
python scripts/preprocess.py
python scripts/extract_gpac.py

# 2. Primary 77-configuration nested LOSO search, apparent vs. nested 5-fold, hold-out check, 10-seed sweep
python scripts/run_search.py --quick          # seed 42 reference run
python scripts/run_search.py                  # full run including seeds 0-9

# 3. Group-level statistics (Table I, sex/age & band-power adjusted ORs, surrogate test)
python scripts/run_group_stats.py

# 4. Fixed-depth nested LOSO, classifier comparison & RF depth sweep (Table III)
python scripts/run_fixed_depth.py --quick
python scripts/run_classifiers.py --quick     # seed 42; omit --quick for 10-seed sweep

# 5. Sensitivity analyses (drop-pair, band-pair shares, aggregation, window counts, reference, PAC params)
python scripts/run_sensitivity.py --quick

# 6. Pipeline & FIR filter response figures
python scripts/make_figures.py

# 7. Verification tests
python tests/test_reproduction.py
```

---

## Reproducibility Notes

- Reference random seed: `42` (forests, CV splits, bootstrap resamples with 2,000 stratified iterations). Multi-seed stability is evaluated across seeds `0–9`.
- Single-threaded BLAS/OpenMP environment variables are set automatically upon importing `gpac` for deterministic cross-platform execution.

---

## Acknowledgments

Research is generously supported by the Natural Sciences and Engineering Research Council of Canada (NSERC), Compute Ontario (computeontario.ca), and the Digital Research Alliance of Canada (alliancecan.ca). The authors also thank James Rupert and Christopher Knight for their valuable contributions to this work.
