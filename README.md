# AD-GPAC Research

[![DOI](https://sandbox.zenodo.org/badge/1073300348.svg)](https://handle.test.datacite.org/10.5072/zenodo.507871)


Automated detection of Alzheimer's disease (AD) using **Generalised Phase-Amplitude Coupling (GPAC)** features extracted from resting-state EEG, classified with a Random Forest.

---

## Repository Structure

```
AD-GPAC Research/
|-- gpac_features.zip/                  # Per-subject GPAC feature CSVs (raw data)
|   `-- sub-XXX_gpac_features.csv
|-- EEG-preprocessing.ipynb         # Step 1 - raw EEG cleaning & epoch extraction
|-- EEG-to-GPAC.ipynb               # Step 2 - compute GPAC features from EEG epochs
|-- ADGPAC-RF-model.ipynb           # Step 3 - train & evaluate the best RF classifier
|-- analysis.ipynb                  # Step 4 - statistical analysis & visualisation
|-- Classification_of_Alzheimer_s_Disease_Using_EEG_Phase_Amplitude_Coupling.pdf  
`-- README.md
```

---

## Pipeline Overview

```
Raw EEG
  |
  v
EEG-preprocessing.ipynb
  |
  v
EEG-to-GPAC.ipynb --> gpac_features/
                            |
                            v
                  ADGPAC-RF-model.ipynb
                            |
                            v
                       analysis.ipynb
```

---

## Notebooks

### `EEG-preprocessing.ipynb`
Loads raw EEG recordings, applies band-pass filtering, removes artefacts, and
segments the signal into analysis windows.

**Output:** cleaned, epoched EEG ready for feature extraction.

---

### `EEG-to-GPAC.ipynb`
Computes GPAC for each frequency-band coupling pair across a 6x6 spatial grid
of electrode pairs.

**Inputs:** preprocessed EEG epochs

**Outputs:** `gpac_features/sub-XXX_gpac_features.csv` - 648 features per
window per subject (9 coupling pairs x 2 statistics [Mean, SD] x 36 spatial
locations).

Frequency bands:

| Band  | Range (Hz) |
|-------|-----------|
| Delta | 1 - 4     |
| Theta | 4 - 8     |
| Alpha | 8 - 12    |
| Beta  | 12 - 30   |
| Gamma | 30 - 45   |

---

### `ADGPAC-RF-model.ipynb`
Trains and evaluates the **best Random Forest model** (k=24 features, max depth=3).

Key steps:
1. Load and aggregate GPAC features (median across windows per subject).
2. Rank all 648 features by importance; select top 24.
3. 5-fold stratified cross-validation with AUC, accuracy, and F1 reporting.
4. Optimal decision threshold via Youden's J index.
5. Hold-out validation on two withheld subjects (`sub-014`, `sub-038`).

**Outputs:**

| File | Description |
|------|-------------|
| `top24_importance.png` | Bar chart of the 24 selected feature importances |
| `model_results.png` | 3-panel: 5-fold ROC curves, OOF score box plot, hold-out predictions |
| `k24_d3_importance_heatmaps.png` | 6x6 spatial importance heatmaps for all 9 coupling pairs |

---

### `analysis.ipynb`
Standalone analysis notebook. Run after `ADGPAC-RF-model.ipynb`, or independently
(it re-derives the top-24 feature set internally from the data).

| Cell | Content |
|------|---------|
| **Setup** | Loads data, ranks features, builds `X_train`, `X_best`, `y_train` |
| **Mann-Whitney / Box Plots** | Non-parametric AD vs HC group comparison per coupling pair |
| **Model Comparison** | Nested pair-ablation ROC curves |
| **t-SNE Embedding** | 2-D subject embedding: all features vs top-24 |

**Outputs:**

| File | Description |
|------|-------------|
| `pac_boxplots.png` | Box plots with individual subject points and Mann-Whitney p-values |
| `Global_PAC_Summary_Table.xlsx` | Median and p-value per coupling pair |
| `roc_comparison.png` | Multi-model ROC comparison (nested pair ablation) |
| `roc_comparison_summary.csv` | AUC +/- std for each model in the comparison |
| `roc_caption.txt` | Figure caption text for the ROC comparison |
| `tsne_embedding.png` | t-SNE scatter: all features vs top-24 |

---

## Data

### `gpac_features/`
One CSV per subject: `sub-XXX_gpac_features.csv`.

Subjects `sub-014` and `sub-038` are held out from all training and used only
for final validation.

**Column naming:** `{PairName}_{Stat}_{GridIndex}`
- Example: `Delta_Alpha_Mean_0` through `Delta_Alpha_SD_35`

| Column | Values |
|--------|--------|
| PairName | Delta_Alpha, Delta_Beta, Delta_Gamma, Delta_Theta, Alpha_Beta, Alpha_Gamma, Theta_Alpha, Theta_Beta, Theta_Gamma |
| Stat | Mean (spatial average), SD (spatial variability) |
| GridIndex | 0-35 (row-major 6x6 grid) |

**Group labels:** `A` = Alzheimer's Disease, `C` = Healthy Control

---

## Requirements

| Library | Version |
|---------|---------|
| numpy | 2.3.3 |
| pandas | 2.3.3 |
| matplotlib | 3.10.6 |
| seaborn | 0.13.2 |
| scikit-learn | 1.7.2 |
| scipy | 1.16.2 |
| mne | 1.11.0 |
| openpyxl | (any recent) |

Install:
```bash
pip install numpy==2.3.3 pandas==2.3.3 matplotlib==3.10.6 seaborn==0.13.2 scikit-learn==1.7.2 scipy==1.16.2 mne==1.11.0 openpyxl
```

---

## Reproducibility

All random operations use `random_state=42`.
Results are deterministic given the same input data and package versions.

## Additional Notes

`EEG-preprocessing.ipynb` and `EEG-to-GPAC.ipynb` were executed on Kaggle. The Python and library versions used at the time are not currently recorded, but this information can be retrieved upon request. The data files after running `EEG-preprocessing.ipynb` can be found at this [Google Drive](https://drive.google.com/drive/folders/1IQKDFJrElVlAd5baIvIMuYKK8tdIkDeZ?usp=sharing) as a zip file. 
