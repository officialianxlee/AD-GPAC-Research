"""Primary GPAC feature extraction.

Per subject: 20-s windows (step 20 s) with a 2-s buffer on each side; per channel one complex-Morlet CWT
(``cmor5-0.8125``) over the union of the band frequency grids (30 linearly spaced frequencies per band), cropped to the
central 20 s; per phase-amplitude pair, per-channel PAC via the Tort algorithm (18 phase bins) for every
(amplitude frequency, phase frequency) cell; the channel mean gives the 30 x 30 GPAC matrix, which
is pooled into a 6 x 6 grid of block means and block SDs (72 features per pair, 648 per window).

The stored ``gpac_features`` CSVs were produced with ``pywt.cwt``'s default (``method="conv"``), which is the default
here. Against the stored CSV (sub-003, first 2 windows, pywt 1.8.0) both methods agree to about 1e-16 absolute
(``conv`` 1.03e-16, ``fft`` 1.02e-16; neither is bit-identical, max relative difference ~7e-12). ``method="fft"`` is
faster; the linked-ear features and the per-channel PAC / band-power files were produced with it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pywt

from .config import BANDS, PA_PAIRS, WINDOW_META


@dataclass(frozen=True)
class GpacParams:
    wavelet: str = "cmor5-0.8125"
    window_sec: float = 20.0
    step_sec: float = 20.0
    buffer_sec: float = 2.0
    n_bins_phase: int = 18
    grid_size: int = 6
    n_freqs_per_band: int = 30
    channel_agg: str = "mean"     # "mean" or "median"
    resample_hz: float = 0.0      # 0 disables


# ============================================================================================ labels
def load_labels(participants_tsv: Path, subject_col: str = "participant_id", group_col: str = "Group",
                ad_values: Sequence[str] = ("A", "AD"),
                control_values: Sequence[str] = ("C", "Control", "CN")) -> Dict[str, int]:
    """Subject -> label (AD 1, HC 0). Subjects of other groups (FTD) are absent and get label -1 at extraction."""
    df = pd.read_csv(participants_tsv, sep="\t")
    if subject_col not in df.columns:
        raise ValueError(f"participants.tsv missing column {subject_col}. Columns={list(df.columns)}")
    if group_col not in df.columns:
        raise ValueError(f"participants.tsv missing column {group_col}. Columns={list(df.columns)}")
    labels: Dict[str, int] = {}
    for _, row in df.iterrows():
        sid = str(row[subject_col]).strip()
        grp = str(row[group_col]).strip()
        if grp in ad_values:
            labels[sid] = 1
        elif grp in control_values:
            labels[sid] = 0
    return labels


def subject_id_from_file(p: Path) -> str:
    """``sub-001_preprocessed_raw.fif`` -> ``sub-001``."""
    return Path(p).name.split("_")[0]


# ============================================================================================ frequencies
def build_band_freqs(n_freqs_per_band: int) -> Dict[str, np.ndarray]:
    band_freqs: Dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in BANDS.items():
        band_freqs[name] = np.linspace(fmin, fmax, n_freqs_per_band, dtype=np.float64)
    return band_freqs


def build_global_freqs(band_freqs: Dict[str, np.ndarray]) -> np.ndarray:
    """Sorted union of all band frequencies (rounded to 1e-8, so shared band edges appear once)."""
    all_freqs = np.concatenate(list(band_freqs.values()), axis=0)
    keys = np.round(all_freqs, 8)
    uniq_keys = np.unique(keys)
    return uniq_keys.astype(np.float64)


def freq_index_map(global_freqs: np.ndarray) -> Dict[float, int]:
    return {float(f): i for i, f in enumerate(global_freqs)}


def indices_for_band(band_freqs: np.ndarray, fmap: Dict[float, int]) -> np.ndarray:
    keys = np.round(band_freqs, 8).astype(np.float64)
    idx = [fmap[float(k)] for k in keys]
    return np.array(idx, dtype=np.int64)


def scales_for_freqs(global_freqs: np.ndarray, fs_hz: float, wavelet: str) -> np.ndarray:
    """CWT scales; ``pywt.frequency2scale`` takes frequency normalised by the sampling rate (cycles per sample)."""
    f_norm = global_freqs / fs_hz
    scales = pywt.frequency2scale(wavelet, f_norm)
    return np.asarray(scales, dtype=np.float64)


# ============================================================================================ Tort algorithm (PAC)
def tort_mi_matrix(phase: np.ndarray, amp: np.ndarray, n_bins: int) -> np.ndarray:
    """Per-channel PAC (Tort algorithm) for all (amplitude frequency, phase frequency) pairs.

    phase: (n_phase_freq, T) angles in radians; amp: (n_amp_freq, T) non-negative amplitudes.
    Returns mi: (n_amp_freq, n_phase_freq).
    """
    if phase.ndim != 2 or amp.ndim != 2:
        raise ValueError("phase and amp must be 2D arrays")
    n_p, T = phase.shape
    n_a, T2 = amp.shape
    if T != T2:
        raise ValueError("phase and amp must have same time length")

    edges = np.linspace(-np.pi, np.pi, n_bins + 1, dtype=np.float64)  # bin edges on [-pi, pi)
    log_nb = math.log(n_bins)
    mi = np.zeros((n_a, n_p), dtype=np.float64)

    for j in range(n_p):
        ph = phase[j]
        idx = np.digitize(ph, edges) - 1
        idx[idx == n_bins] = n_bins - 1
        idx[idx < 0] = 0

        onehot = np.zeros((T, n_bins), dtype=np.float64)
        onehot[np.arange(T), idx] = 1.0

        counts = onehot.sum(axis=0)
        safe_counts = np.where(counts > 0, counts, 1.0)

        sums = amp @ onehot
        means = sums / safe_counts

        denom = means.sum(axis=1, keepdims=True)
        nonzero = denom.squeeze() > 0
        if not np.any(nonzero):
            continue

        P = np.zeros_like(means)
        P[nonzero] = means[nonzero] / denom[nonzero]

        with np.errstate(divide="ignore", invalid="ignore"):
            term = P * np.log(P * n_bins)
        term = np.nan_to_num(term, nan=0.0, posinf=0.0, neginf=0.0)
        kl = term.sum(axis=1)
        mi[:, j] = kl / log_nb

    return mi


# ============================================================================================ pooling
def grid_features(mi_matrix: np.ndarray, grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Block means and block SDs (ddof 0) of a ``grid`` x ``grid`` partition, row-major (amplitude rows)."""
    n_rows, n_cols = mi_matrix.shape
    means: List[float] = []
    stds: List[float] = []
    for r in range(grid):
        r_start = int(r * (n_rows / grid))
        r_end = int((r + 1) * (n_rows / grid))
        for c in range(grid):
            c_start = int(c * (n_cols / grid))
            c_end = int((c + 1) * (n_cols / grid))
            block = mi_matrix[r_start:r_end, c_start:c_end]
            if block.size == 0:
                means.append(0.0)
                stds.append(0.0)
            else:
                means.append(float(np.mean(block)))
                stds.append(float(np.std(block, ddof=0)))
    return np.asarray(means, dtype=np.float64), np.asarray(stds, dtype=np.float64)


def build_feature_columns(grid: int = 6) -> List[str]:
    """``<Phase>_<Amp>_Mean_0..`` then ``<Phase>_<Amp>_SD_0..`` for each pair in ``PA_PAIRS`` order."""
    cols = []
    for phase_band, amp_band in PA_PAIRS:
        base = f"{phase_band}_{amp_band}"
        for i in range(grid * grid):
            cols.append(f"{base}_Mean_{i}")
        for i in range(grid * grid):
            cols.append(f"{base}_SD_{i}")
    return cols


def feature_columns() -> List[str]:
    """The 648 submitted GPAC feature names, in CSV order."""
    return build_feature_columns(6)


# ============================================================================================ subject
def window_starts(n_samples: int, fs: float, params: GpacParams = GpacParams()) -> List[int]:
    """Window start samples; every window has a full buffer on both sides."""
    win_samp = int(round(params.window_sec * fs))
    step_samp = int(round(params.step_sec * fs))
    buf_samp = int(round(params.buffer_sec * fs))
    start_min = buf_samp
    start_max = n_samples - win_samp - buf_samp
    if start_max < start_min:
        return []
    return list(range(start_min, start_max + 1, step_samp))


def extract_subject(fif_path: Path | str, label: int = -1, params: GpacParams = GpacParams(),
                    cwt_method: str = "conv", max_windows: int | None = None,
                    file_field: str | None = None) -> pd.DataFrame | None:
    """GPAC features of one preprocessed recording: one row per 20-s window, 7 meta + 648 feature columns.

    ``label``: 1 AD, 0 HC, -1 other. ``cwt_method``: ``"conv"`` (pywt default, used for the stored CSVs) or
    ``"fft"``. ``max_windows`` keeps only the first windows (for checks). ``file_field`` is written to the ``File``
    column (default: the path as given). Returns ``None`` if the recording yields no window.
    """
    import mne
    file_path = Path(fif_path)
    sub_id = subject_id_from_file(file_path)
    raw = mne.io.read_raw_fif(file_path, preload=True, verbose="ERROR")
    raw.pick_types(eeg=True, exclude=())
    if raw.get_data().size == 0:
        return None
    if params.resample_hz and params.resample_hz > 0:
        raw.resample(params.resample_hz, npad="auto")

    fs = float(raw.info["sfreq"])
    data = raw.get_data()  # (n_channels, n_times)
    n_channels, n_samples = data.shape

    win_samp = int(round(params.window_sec * fs))
    buf_samp = int(round(params.buffer_sec * fs))
    starts = window_starts(n_samples, fs, params)
    if not starts:
        return None
    if max_windows:
        starts = starts[:max_windows]

    band_freqs = build_band_freqs(params.n_freqs_per_band)
    global_freqs = build_global_freqs(band_freqs)
    fmap = freq_index_map(global_freqs)
    band_indices = {b: indices_for_band(band_freqs[b], fmap) for b in BANDS.keys()}
    scales = scales_for_freqs(global_freqs, fs, params.wavelet)

    out_rows: List[Dict[str, object]] = []
    feat_cols = build_feature_columns(params.grid_size)

    for w_idx, s0 in enumerate(starts):
        seg0 = s0 - buf_samp
        seg1 = s0 + win_samp + buf_samp
        segment = data[:, seg0:seg1]  # (n_channels, win + 2*buf)
        v0 = buf_samp                 # valid crop is always [buf, buf + win)
        v1 = buf_samp + win_samp
        if v1 > segment.shape[1]:
            continue

        mi_sum: Dict[Tuple[str, str], np.ndarray] = {}
        mi_stack: Dict[Tuple[str, str], List[np.ndarray]] = {}
        for pb, ab in PA_PAIRS:
            if params.channel_agg == "mean":
                mi_sum[(pb, ab)] = np.zeros((params.n_freqs_per_band, params.n_freqs_per_band), dtype=np.float64)
            else:
                mi_stack[(pb, ab)] = []

        for ch in range(n_channels):  # one CWT per channel, indexed for each pair
            sig = segment[ch].astype(np.float64, copy=False)
            try:
                coeffs, _ = pywt.cwt(sig, scales, params.wavelet, method=cwt_method)
            except Exception:
                coeffs, _ = pywt.cwt(sig, scales, params.wavelet, sampling_period=1.0 / fs, method=cwt_method)
            coeffs = coeffs[:, v0:v1]  # crop to central 20 s
            phase_all = np.angle(coeffs)
            amp_all = np.abs(coeffs)
            for pb, ab in PA_PAIRS:
                mi = tort_mi_matrix(phase=phase_all[band_indices[pb], :], amp=amp_all[band_indices[ab], :],
                                    n_bins=params.n_bins_phase)
                if params.channel_agg == "mean":
                    mi_sum[(pb, ab)] += mi
                else:
                    mi_stack[(pb, ab)].append(mi)

        row: Dict[str, object] = {
            "Subject": sub_id,
            "Label": int(label),
            "File": str(file_path) if file_field is None else file_field,
            "FS_Hz": float(fs),
            "WinIdx": int(w_idx),
            "StartSec": float(s0 / fs),
            "EndSec": float((s0 + win_samp) / fs),
        }
        for pb, ab in PA_PAIRS:
            if params.channel_agg == "mean":
                mi_global = mi_sum[(pb, ab)] / float(max(1, n_channels))   # channel mean -> GPAC matrix
            else:
                mats = mi_stack[(pb, ab)]
                if len(mats) == 0:
                    mi_global = np.zeros((params.n_freqs_per_band, params.n_freqs_per_band), dtype=np.float64)
                else:
                    mi_global = np.median(np.stack(mats, axis=0), axis=0)
            means, sds = grid_features(mi_global, params.grid_size)
            base = f"{pb}_{ab}"
            for i in range(params.grid_size * params.grid_size):
                row[f"{base}_Mean_{i}"] = float(means[i])
            for i in range(params.grid_size * params.grid_size):
                row[f"{base}_SD_{i}"] = float(sds[i])
        out_rows.append(row)

    if not out_rows:
        return None
    df = pd.DataFrame(out_rows)
    return df[WINDOW_META + feat_cols]


def write_subject_csv(df: pd.DataFrame, out_dir: Path | str) -> Path:
    """Write ``<out_dir>/<Subject>_gpac_features.csv`` (the layout every loader expects)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{df['Subject'].iloc[0]}_gpac_features.csv"
    df.to_csv(out, index=False)
    return out
