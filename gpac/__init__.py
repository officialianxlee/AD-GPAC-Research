"""GPAC: global phase-amplitude coupling features and evaluation code for EEG Alzheimer's classification.

Modules
-------
config             paths (env-overridable), cohort, bands, grids
data               window loading, subject aggregation, hold-out split
models             RF ranking, the 77-configuration nested search, the fixed-depth nested pipeline,
                   the classifier-comparison factory
metrics            bootstrap AUC CI, Youden threshold, threshold metrics, paired bootstrap
stats              rank-biserial, Holm / BH, group tables, logistic-regression adjustments
preprocessing      raw BIDS -> filtered, re-referenced .fif; preprocessing filter characterisation
features           submitted GPAC extraction (CWT, Tort algorithm, 6x6 pooling)
matched_bandwidth  matched-bandwidth PAC / surrogate-Z extraction and PAC-parameter variants
band_power         per-channel relative band power
"""
import os as _os

# Single-threaded BLAS/OpenMP, as in every original analysis script (XGBoost and SVC results depend on it).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "1.0.0"
