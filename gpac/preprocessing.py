"""Preprocessing (EEG-preprocessing.ipynb) and the characterisation of its filters.

Per recording: read the EEGLAB ``.set``; standard 10-20 montage (best effort); MNE FIR band-pass 0.5-45 Hz,
zero-phase, default transition bandwidths; MNE FIR notch at 50 Hz, zero-phase; re-reference to the average
(``reference="average"``, the submitted features) or keep the native linked-earlobe A1-A2 reference
(``reference="linked_ear"``, the reference-robustness check); save as ``.fif``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

L_FREQ = 0.5
H_FREQ = 45.0
NOTCH_FREQ = 50.0
FS = 500.0


def find_set_file(raw_dir: Path | str, subject: str) -> Path:
    """First ``*.set`` file of ``<raw_dir>/<subject>/eeg``."""
    files = list((Path(raw_dir) / subject / "eeg").glob("*.set"))
    if not files:
        raise FileNotFoundError(f"no .set file for {subject} under {raw_dir}")
    return files[0]


def preprocess_raw(set_path: Path | str, reference: str = "average"):
    """Load and filter one recording; returns the MNE ``Raw`` object."""
    import mne
    if reference not in ("average", "linked_ear"):
        raise ValueError(reference)
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    try:
        raw.set_montage("standard_1020")
    except ValueError:
        pass  # continue even if channel names are non-standard
    raw.filter(L_FREQ, H_FREQ, method="fir", phase="zero", verbose=False)
    raw.notch_filter(NOTCH_FREQ, method="fir", phase="zero", verbose=False)
    if reference == "average":
        raw.set_eeg_reference("average", projection=False, verbose=False)
    # reference == "linked_ear": no re-referencing, the native A1-A2 reference is kept
    return raw


def preprocess_subject(set_path: Path | str, out_path: Path | str, reference: str = "average") -> Path:
    """Preprocess one recording and save it as ``out_path`` (``sub-XXX_preprocessed_raw.fif``)."""
    raw = preprocess_raw(set_path, reference)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(out_path, overwrite=True, verbose=False)
    return out_path


# ===================================================================================== filter characterisation
def bandpass_kernel(fs: float = FS) -> np.ndarray:
    """FIR kernel of the band-pass, MNE defaults (as ``raw.filter`` designs it)."""
    import mne
    return mne.filter.create_filter(None, fs, L_FREQ, H_FREQ, method="fir", phase="zero", verbose=False)


F_EVAL = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 30.0, 40.0, 45.0, 48.0, 50.0)


def filter_response_table(fs: float = FS, f_eval=F_EVAL) -> dict:
    """Band-pass and notch gain (dB) and residual phase at ``f_eval``.

    Band-pass: ``freqz`` of the kernel with the linear-phase delay removed. Notch: ``notch_filter`` applied to a
    centred 60-s impulse, FFT with the impulse position removed.
    """
    import mne
    from scipy.signal import freqz
    bp = bandpass_kernel(fs)
    nt_kw = dict(method="fir", phase="zero", verbose=False)
    f_eval = np.array(f_eval)
    w, h = freqz(bp, worN=f_eval, fs=fs)
    sym_err = float(np.max(np.abs(bp - bp[::-1])))
    delay = (len(bp) - 1) / 2
    ph = np.unwrap(np.angle(h * np.exp(1j * 2 * np.pi * f_eval / fs * delay)))  # residual phase after delay compensation
    imp = np.zeros(int(60 * fs)); imp[len(imp) // 2] = 1.0
    nimp = mne.filter.notch_filter(imp[None, :], fs, NOTCH_FREQ, **nt_kw)[0]
    H = np.fft.rfft(nimp); fr = np.fft.rfftfreq(len(nimp), 1 / fs)
    centre = len(imp) // 2
    Hn = H * np.exp(1j * 2 * np.pi * fr * centre / fs)  # remove the impulse position -> pure filter response
    idx = [int(np.argmin(np.abs(fr - f))) for f in f_eval]
    return dict(mne=mne.__version__,
                bandpass=dict(n_taps=len(bp), duration_s=len(bp) / fs, symmetric_max_abs_diff=sym_err,
                              l_trans_bw_default="min(max(0.25*l,2),l) = 0.5 Hz",
                              h_trans_bw_default="min(max(0.25*h,2),fs/2-h) = 11.25 Hz"),
                response=[dict(f_hz=float(f), bp_gain_db=float(20 * np.log10(abs(hh))), bp_residual_phase_rad=float(p),
                               notch_gain_db=float(20 * np.log10(abs(Hn[i]))), notch_residual_phase_rad=float(np.angle(Hn[i])))
                          for f, hh, p, i in zip(f_eval, h, ph, idx)])


def fif_filter_header(fif_path: Path | str) -> dict:
    """High-pass, low-pass and sampling rate stored in a preprocessed ``.fif`` header."""
    import mne
    hdr = mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR").info
    return dict(highpass=hdr["highpass"], lowpass=hdr["lowpass"], sfreq=hdr["sfreq"])


def combined_response(fs: float = FS, duration_s: float = 120.0):
    """Zero-phase frequency responses of the band-pass alone and of band-pass + notch, from a centred impulse
    filtered exactly as in preprocessing. Returns ``(f, H_bp, H_all, n_taps)``."""
    import mne
    n = int(duration_s * fs)
    imp = np.zeros(n); c = n // 2; imp[c] = 1.0
    x = mne.filter.filter_data(imp[None, :], fs, L_FREQ, H_FREQ, method="fir", phase="zero", verbose=False)
    x = mne.filter.notch_filter(x, fs, NOTCH_FREQ, method="fir", phase="zero", verbose=False)[0]
    y_bp = mne.filter.filter_data(imp[None, :], fs, L_FREQ, H_FREQ, method="fir", phase="zero", verbose=False)[0]
    f = np.fft.rfftfreq(n, 1 / fs)
    shift = np.exp(1j * 2 * np.pi * f * c / fs)  # remove the impulse position -> zero-phase response
    return f, np.fft.rfft(y_bp) * shift, np.fft.rfft(x) * shift, len(bandpass_kernel(fs))


def gain_db(H: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(H), 1e-12))


def filter_figure_values(fs: float = FS) -> dict:
    """The values printed on the supplementary filter-response figure (figure_values.json)."""
    import mne
    f, H_bp, H_all, n_taps = combined_response(fs)
    db = gain_db
    band = (f >= 1) & (f <= 45)
    return dict(
        mne=mne.__version__, n_taps=n_taps,
        passband_1_45_bp_db_min=float(db(H_bp)[band].min()), passband_1_45_bp_db_max=float(db(H_bp)[band].max()),
        passband_1_45_all_db_min=float(db(H_all)[band].min()), passband_1_45_all_db_max=float(db(H_all)[band].max()),
        max_abs_phase_rad_0p25_48=float(np.abs(np.angle(H_all[(f >= 0.25) & (f <= 48)])).max()),
        bp_db_at=dict((str(fr), float(db(H_bp)[np.argmin(np.abs(f - fr))])) for fr in (0.5, 1, 40, 45, 48, 50, 56.25)),
    )
