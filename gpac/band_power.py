"""Per-channel relative band power on the GPAC windows (spectral covariate for the band-power adjustment).

Per 20-s window (same windows and 2-s buffers as :mod:`gpac.features`) and channel: Welch PSD of the central 20 s
(4-s Hann segments, scipy defaults otherwise); relative power of each band = band power / power in 1-45 Hz. Band
limits are half-open ``[lo, hi)`` except Gamma, which includes 45 Hz. Column names: ``<channel>__relpow_<Band>``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BANDS
from .features import GpacParams, subject_id_from_file


def relative_band_power(x: np.ndarray, fs: float) -> dict[str, float]:
    """Relative band power of one channel's window."""
    from scipy.signal import welch
    f, pxx = welch(x, fs=fs, nperseg=int(4 * fs))
    tot = pxx[(f >= 1) & (f <= 45)].sum()
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi) if b != "Gamma" else (f >= lo) & (f <= hi)
        out[b] = float(pxx[m].sum() / tot)
    return out


def extract_subject(fif_path: Path | str, label: int, max_windows: int | None = None,
                    subject: str | None = None) -> pd.DataFrame:
    """One row per window: Subject, Label, WinIdx, StartSec, then ``<ch>__relpow_<Band>`` per channel."""
    import mne
    sub = subject or subject_id_from_file(Path(fif_path))
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose="ERROR")
    raw.pick_types(eeg=True, exclude=())
    p = GpacParams()
    fs = float(raw.info["sfreq"]); data = raw.get_data(); chs = raw.ch_names
    n_ch, n_samp = data.shape
    win, step, buf = (int(round(x * fs)) for x in (p.window_sec, p.step_sec, p.buffer_sec))
    starts = list(range(buf, n_samp - win - buf + 1, step))
    if max_windows:
        starts = starts[:max_windows]
    rows = []
    for w, s0 in enumerate(starts):
        seg = data[:, s0 - buf:s0 + win + buf]
        row = {"Subject": sub, "Label": label, "WinIdx": w, "StartSec": s0 / fs}
        for ch in range(n_ch):
            for b, v in relative_band_power(seg[ch, buf:buf + win], fs).items():
                row[f"{chs[ch]}__relpow_{b}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def load_relpow(power_dir: Path | str, pattern: str = "sub-*_channel_pac.csv") -> pd.DataFrame:
    """Window rows (Subject + ``__relpow_`` columns) of all per-subject files in ``power_dir`` (sorted)."""
    files = sorted(Path(power_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} files in {power_dir}")
    frames, cols = [], None
    for f in files:
        d = pd.read_csv(f)
        cols = cols or [c for c in d.columns if "__relpow_" in c]
        frames.append(d[["Subject"] + cols])
    return pd.concat(frames, ignore_index=True)


def subject_band_power(windows: pd.DataFrame) -> pd.DataFrame:
    """Subject x band table: per-channel subject medians over windows, then the mean over channels."""
    cols = [c for c in windows.columns if "__relpow_" in c]
    P = windows.groupby("Subject")[cols].median().add_prefix("pow_")
    return pd.DataFrame({b: P[[c for c in P.columns if c.endswith(f"relpow_{b}")]].mean(1)
                         for b in ["Delta", "Theta", "Alpha", "Beta", "Gamma"]})
