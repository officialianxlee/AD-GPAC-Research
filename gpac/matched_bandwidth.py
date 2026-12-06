"""Matched-bandwidth PAC extraction: raw PAC, surrogate-normalized Z, and PAC-parameter variants.

Same bands, frequency grid, 20-s windows with 2-s buffers, Tort algorithm (18 bins), channel mean and 6 x 6 pooling as
the submitted features (:mod:`gpac.features`). Only the time-frequency filters differ: frequency-domain Gaussian
(complex Morlet) filters with an explicit half-power half-width, narrow for phase (f/10) and as wide as the phase
frequency for amplitude, with PAC defined only where f_amp >= 2 f_phase (NaN elsewhere; grid
blocks without any valid cell are NaN).

* **Raw matched-bandwidth PAC**: per-cell Tort-algorithm PAC averaged across channels.
* **Surrogate-normalized Z**: PAC z-scored against 50 circular-shift surrogates (evaluated at 100 Hz for both observed and surrogates).
* **Variants**: ``P0`` (baseline 18-bin 20-s), ``B12`` / ``B24`` (12 / 24 phase bins), ``LOG`` (geometric 6 x 6 block
  edges), ``W10`` (10-s windows, 10-s step).

Every function returns DataFrames, and :func:`write_csv` writes one CSV per subject in the standard feature layout.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as sfft

from .config import PA_PAIRS
from .features import GpacParams, build_band_freqs, subject_id_from_file

N_BINS = 18
N_SURR = 50
SURR_SEED = 42
AMP_OVER_PHASE = 2.0      # validity rule: f_amp >= 2 * f_phase
PHASE_HW_RATIO = 0.10     # phase filter half-width = f / 10 (matches cmor5-0.8125)
DECIM = 5                 # surrogate PAC on every 5th sample (100 Hz); filtered signals are < 25 Hz in content
_HP = np.sqrt(np.log(2.0))  # amplitude-response half-power point of a Gaussian: hw = sigma*sqrt(ln 2)

BAND_FREQS = build_band_freqs(30)
VARIANT_BINS = (12, 18, 24)


# ============================================================================================ filtering
def analytic_bank(X: np.ndarray, freqs_fft: np.ndarray, fc: np.ndarray, hw: np.ndarray) -> np.ndarray:
    """Analytic signals for centre frequencies ``fc`` (n,) with half-power half-widths ``hw`` (n,).

    ``X`` is the full FFT of the signal (N,). Returns complex (n, N) time series.
    """
    sigma = (hw / _HP)[:, None]
    G = np.exp(-0.5 * ((freqs_fft[None, :] - fc[:, None]) / sigma) ** 2)
    G[:, freqs_fft <= 0] = 0.0
    return sfft.ifft(2.0 * G * X[None, :], axis=1)


# ============================================================================================ Tort algorithm (PAC)
def _onehot(phase: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    oh = np.zeros((phase.size, n_bins)); oh[np.arange(phase.size), idx] = 1.0
    return oh


def _mi_from_sums(sums: np.ndarray, counts: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    means = sums / np.where(counts > 0, counts, 1.0)
    P = means / means.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.nan_to_num(P * np.log(P * n_bins))
    return t.sum(axis=-1) / np.log(n_bins)


def mi_bins(amp: np.ndarray, phase: np.ndarray, nb: int) -> np.ndarray:
    """Per-channel PAC of every amplitude row against one phase series with ``nb`` phase bins (variant extraction)."""
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, nb - 1)
    oh = np.zeros((phase.size, nb)); oh[np.arange(phase.size), idx] = 1.0
    sums, counts = amp @ oh, oh.sum(0)
    means = sums / np.where(counts > 0, counts, 1.0)
    P = means / means.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.nan_to_num(P * np.log(P * nb))
    return t.sum(axis=-1) / np.log(nb)


def pair_mi(sig_fft, freqs_fft, crop, f_ph, f_am, amp_hw_mode="phase", shifts=None):
    """PAC matrix (n_amp, n_phase) of one channel; NaN where f_amp < 2 f_phase.

    ``amp_hw_mode``: ``"phase"`` -> amplitude half-width = f_phase (matched bandwidth); ``"narrow"`` -> f_amp / 10.
    Returns ``(pac, z)``; ``z`` is the surrogate z-scored PAC (``None`` if ``shifts`` is None).
    """
    ph = np.angle(analytic_bank(sig_fft, freqs_fft, f_ph, PHASE_HW_RATIO * f_ph)[:, crop])
    n_a, n_p = len(f_am), len(f_ph)
    mi = np.full((n_a, n_p), np.nan)
    z = np.full((n_a, n_p), np.nan) if shifts is not None else None
    narrow_amp = None
    if amp_hw_mode == "narrow":
        narrow_amp = np.abs(analytic_bank(sig_fft, freqs_fft, f_am, PHASE_HW_RATIO * f_am)[:, crop])
    for j in range(n_p):
        valid = f_am >= AMP_OVER_PHASE * f_ph[j] if amp_hw_mode == "phase" else np.ones(n_a, bool)
        if not valid.any():
            continue
        if amp_hw_mode == "phase":
            amp = np.abs(analytic_bank(sig_fft, freqs_fft, f_am[valid], np.full(valid.sum(), f_ph[j]))[:, crop])
        else:
            amp = narrow_amp[valid]
        oh = _onehot(ph[j]); counts = oh.sum(0)
        mi[valid, j] = _mi_from_sums(amp @ oh, counts)          # full resolution
        if shifts is not None:
            # observed and surrogate PAC both at DECIM resolution, so the sample-size bias cancels
            amp_d = amp[:, ::DECIM]; oh_d = _onehot(ph[j, ::DECIM]); c_d = oh_d.sum(0)
            obs = _mi_from_sums(amp_d @ oh_d, c_d)
            sur = np.stack([_mi_from_sums(np.roll(amp_d, s, axis=1) @ oh_d, c_d) for s in shifts])
            z[valid, j] = (obs - sur.mean(0)) / sur.std(0, ddof=1)
    return mi, z


def pair_mats(X, freqs_fft, crop, f_ph, f_am, bins):
    """``{nb: PAC matrix}`` of one channel for several bin counts (matched bandwidth, NaN where f_amp < 2 f_phase)."""
    ph = np.angle(analytic_bank(X, freqs_fft, f_ph, PHASE_HW_RATIO * f_ph)[:, crop])
    out = {nb: np.full((len(f_am), len(f_ph)), np.nan) for nb in bins}
    for j in range(len(f_ph)):
        valid = f_am >= AMP_OVER_PHASE * f_ph[j]
        if not valid.any():
            continue
        amp = np.abs(analytic_bank(X, freqs_fft, f_am[valid], np.full(valid.sum(), f_ph[j]))[:, crop])
        for nb in bins:
            out[nb][valid, j] = mi_bins(amp, ph[j], nb)
    return out


# ============================================================================================ pooling
def grid_features_nan(m: np.ndarray, grid: int = 6):
    """6 x 6 block means / SDs ignoring NaN cells; NaN for blocks without any valid cell."""
    n_r, n_c = m.shape
    means, sds = [], []
    for r in range(grid):
        for c in range(grid):
            b = m[int(r * n_r / grid):int((r + 1) * n_r / grid), int(c * n_c / grid):int((c + 1) * n_c / grid)]
            if np.isfinite(b).any():
                means.append(float(np.nanmean(b))); sds.append(float(np.nanstd(b)))
            else:
                means.append(np.nan); sds.append(np.nan)
    return means, sds


def log_edges(freqs: np.ndarray, grid: int = 6) -> list[slice]:
    """Index slices for ``grid`` blocks whose frequency edges are geometrically spaced over the band."""
    e = np.geomspace(freqs[0], freqs[-1], grid + 1)
    cuts = [0] + [int(np.searchsorted(freqs, x, side="left")) for x in e[1:-1]] + [len(freqs)]
    return [slice(cuts[i], cuts[i + 1]) for i in range(grid)]


def pool_log(m: np.ndarray, f_am: np.ndarray, f_ph: np.ndarray, grid: int = 6):
    rs, cs = log_edges(f_am, grid), log_edges(f_ph, grid)
    means, sds = [], []
    for r in rs:
        for c in cs:
            b = m[r, c]
            if b.size and np.isfinite(b).any():
                means.append(float(np.nanmean(b))); sds.append(float(np.nanstd(b)))
            else:
                means.append(np.nan); sds.append(np.nan)
    return means, sds


def _row(sub, label, w, start, pooled):
    row = {"Subject": sub, "Label": label, "WinIdx": w, "StartSec": start}
    for (pb, ab), (means, sds) in pooled.items():
        for i in range(36):
            row[f"{pb}_{ab}_Mean_{i}"] = means[i]
        for i in range(36):
            row[f"{pb}_{ab}_SD_{i}"] = sds[i]
    return row


def _load_eeg(fif_path):
    import mne
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose="ERROR")
    raw.pick("eeg")
    return float(raw.info["sfreq"]), raw.get_data()


# ============================================================================================ subjects
def extract_subject(fif_path: Path | str, label: int, amp_hw_mode: str = "phase", with_z: bool = True,
                    max_windows: int | None = None, subject: str | None = None):
    """R3-MI (and R3-Z) features of one recording. Returns ``(df_mi, df_z)`` (``df_z`` is None if not ``with_z``).

    Columns: Subject, Label, WinIdx, StartSec + 648 features in the submitted order. The surrogate shifts are drawn
    once per subject from ``default_rng(42)`` (50 shifts between 1 s and 19 s, at 100 Hz).
    """
    sub = subject or subject_id_from_file(Path(fif_path))
    p = GpacParams()
    fs, data = _load_eeg(fif_path)
    win, step, buf = (int(round(x * fs)) for x in (p.window_sec, p.step_sec, p.buffer_sec))
    starts = list(range(buf, data.shape[1] - win - buf + 1, step))
    if max_windows:
        starts = starts[:max_windows]
    seg_len = win + 2 * buf
    freqs_fft = sfft.fftfreq(seg_len, 1 / fs)
    crop = slice(buf, buf + win)
    rng = np.random.default_rng(SURR_SEED)
    shifts = rng.integers(int(1 * fs / DECIM), int(19 * fs / DECIM), N_SURR) if with_z else None

    rows_mi, rows_z = [], []
    for w, s0 in enumerate(starts):
        seg = data[:, s0 - buf:s0 + win + buf]
        acc_mi = {pp: [] for pp in PA_PAIRS}; acc_z = {pp: [] for pp in PA_PAIRS}
        for ch in range(seg.shape[0]):
            X = sfft.fft(seg[ch].astype(np.float64))
            for pb, ab in PA_PAIRS:
                mi, z = pair_mi(X, freqs_fft, crop, BAND_FREQS[pb], BAND_FREQS[ab], amp_hw_mode, shifts)
                acc_mi[(pb, ab)].append(mi)
                if with_z:
                    acc_z[(pb, ab)].append(z)
        for rows, acc in ((rows_mi, acc_mi), (rows_z, acc_z)):
            if rows is rows_z and not with_z:
                continue
            row = {"Subject": sub, "Label": label, "WinIdx": w, "StartSec": s0 / fs}
            for pb, ab in PA_PAIRS:
                gm = np.mean(np.stack(acc[(pb, ab)]), axis=0)   # channel mean -> GPAC matrix
                means, sds = grid_features_nan(gm)
                for i in range(36):
                    row[f"{pb}_{ab}_Mean_{i}"] = means[i]
                for i in range(36):
                    row[f"{pb}_{ab}_SD_{i}"] = sds[i]
            rows.append(row)
    return pd.DataFrame(rows_mi), (pd.DataFrame(rows_z) if with_z else None)


VARIANT_MODES = {"base": (20.0, 20.0), "w10": (10.0, 10.0), "w10o": (10.0, 5.0)}


def extract_variants(fif_path: Path | str, label: int, mode: str = "base", max_windows: int | None = None,
                     subject: str | None = None) -> dict[str, pd.DataFrame]:
    """PAC-parameter variants of R3-MI for one recording.

    ``mode="base"`` -> ``{"P0", "B12", "B24", "LOG"}`` (20-s windows, one filtering pass);
    ``mode="w10"`` -> ``{"W10"}`` (10-s windows, 10-s step). Window buffers are 2 s.
    """
    sub = subject or subject_id_from_file(Path(fif_path))
    fs, data = _load_eeg(fif_path)
    win_s, step_s = VARIANT_MODES[mode]
    win, step, buf = (int(round(x * fs)) for x in (win_s, step_s, 2.0))
    starts = list(range(buf, data.shape[1] - win - buf + 1, step))
    if max_windows:
        starts = starts[:max_windows]
    freqs_fft = sfft.fftfreq(win + 2 * buf, 1 / fs)
    crop = slice(buf, buf + win)
    bins = VARIANT_BINS if mode == "base" else (18,)
    rows = {v: [] for v in (["P0", "B12", "B24", "LOG"] if len(bins) == 3 else [{"w10": "W10", "w10o": "W10o"}[mode]])}
    for w, s0 in enumerate(starts):
        seg = data[:, s0 - buf:s0 + win + buf]
        acc = {pp: {nb: [] for nb in bins} for pp in PA_PAIRS}
        for ch in range(seg.shape[0]):
            X = sfft.fft(seg[ch].astype(np.float64))
            for pb, ab in PA_PAIRS:
                mats = pair_mats(X, freqs_fft, crop, BAND_FREQS[pb], BAND_FREQS[ab], bins)
                for nb in bins:
                    acc[(pb, ab)][nb].append(mats[nb])
        gm = {pp: {nb: np.mean(np.stack(acc[pp][nb]), axis=0) for nb in bins} for pp in PA_PAIRS}
        if len(bins) == 3:
            rows["P0"].append(_row(sub, label, w, s0 / fs, {pp: grid_features_nan(gm[pp][18]) for pp in PA_PAIRS}))
            rows["B12"].append(_row(sub, label, w, s0 / fs, {pp: grid_features_nan(gm[pp][12]) for pp in PA_PAIRS}))
            rows["B24"].append(_row(sub, label, w, s0 / fs, {pp: grid_features_nan(gm[pp][24]) for pp in PA_PAIRS}))
            rows["LOG"].append(_row(sub, label, w, s0 / fs, {(pb, ab): pool_log(gm[(pb, ab)][18], BAND_FREQS[ab], BAND_FREQS[pb])
                                                            for pb, ab in PA_PAIRS}))
        else:
            v = next(iter(rows))
            rows[v].append(_row(sub, label, w, s0 / fs, {pp: grid_features_nan(gm[pp][18]) for pp in PA_PAIRS}))
    return {v: pd.DataFrame(r) for v, r in rows.items()}


def write_csv(df: pd.DataFrame, out_dir: Path | str) -> Path:
    """Write ``<out_dir>/<Subject>_gpac_features.csv``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{df['Subject'].iloc[0]}_gpac_features.csv"
    df.to_csv(out, index=False)
    return out
