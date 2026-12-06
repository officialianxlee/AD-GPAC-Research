"""Preprocessing: raw BIDS EEGLAB recordings (OpenNeuro ds004504) -> filtered, re-referenced ``.fif`` files.

Per subject (``gpac.preprocessing``, the EEG-preprocessing.ipynb logic): read ``<raw>/<sub>/eeg/*.set``; standard
10-20 montage (best effort); MNE FIR band-pass 0.5-45 Hz, zero-phase, default transition bandwidths; MNE FIR notch
at 50 Hz, zero-phase; average reference (default) or the native linked-earlobe A1-A2 reference
(``--reference linked_ear``, the reference-robustness check); save ``<out>/<sub>_preprocessed_raw.fif``.
Existing output files are skipped unless ``--overwrite`` is given (as in the notebook).

Usage::

    python scripts/preprocess.py                                   # all sub-* folders of GPAC_RAW_DIR -> GPAC_FIF_DIR
    python scripts/preprocess.py --subjects sub-001 sub-002 --n-jobs 2
    python scripts/preprocess.py --reference linked_ear --out-dir <folder>
    python scripts/preprocess.py --quick                           # sub-003 into a temporary folder, compared with
                                                                   # the stored GPAC_FIF_DIR file (nothing overwritten)

Output: the ``.fif`` files and ``results/preprocess.json`` (run summary, versions, and the comparison in quick mode or
with ``--compare-dir``).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP)
from gpac import config, preprocessing  # noqa: E402

import numpy as np  # noqa: E402

QUICK_SUBJECT = "sub-003"
FIF_PATTERN = "{sub}_preprocessed_raw.fif"


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    """Versions of the imported modules (``__version__``; package metadata can disagree with the installed code)."""
    import importlib
    out = dict(python=sys.version.split()[0])
    for mod in ("numpy", "sklearn", "pywt", "mne"):
        try:
            out[mod] = importlib.import_module(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def show_path(p: Path | None) -> str | None:
    """Repository-relative path for the JSON; folders outside the repository are not written out."""
    if p is None:
        return None
    try:
        return Path(p).resolve().relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return "<outside repository>"


def all_subjects(raw_dir: Path) -> list[str]:
    """Sorted ``sub-*`` folders of the BIDS tree (EEG-preprocessing.ipynb ``get_all_subjects``)."""
    return sorted(p.name for p in Path(raw_dir).glob("sub-*") if p.is_dir())


def run_one(sub: str, raw_dir: Path, out_dir: Path, reference: str, overwrite: bool) -> dict:
    import mne
    mne.set_log_level("WARNING")
    out = out_dir / FIF_PATTERN.format(sub=sub)
    if out.exists() and not overwrite:
        return dict(subject=sub, status="skipped (exists)")
    t0 = time.time()
    try:
        set_file = preprocessing.find_set_file(raw_dir, sub)
        preprocessing.preprocess_subject(set_file, out, reference=reference)
    except Exception as e:  # noqa: BLE001  (one failing subject must not stop the others, as in the notebook)
        return dict(subject=sub, status=f"error: {type(e).__name__}: {e}")
    return dict(subject=sub, status="processed", seconds=round(time.time() - t0, 1))


def compare_fif(new: Path, ref: Path) -> dict:
    """Signal and header of a re-made ``.fif`` against the stored one.

    Both files store float32 samples, so the tolerance is one float32 epsilon times the largest absolute sample.
    """
    import mne
    a = mne.io.read_raw_fif(new, preload=True, verbose="ERROR")
    b = mne.io.read_raw_fif(ref, preload=True, verbose="ERROR")
    xa, xb = a.get_data(), b.get_data()
    same_shape = xa.shape == xb.shape
    scale = float(np.abs(xb).max())
    tol = float(np.finfo(np.float32).eps) * scale
    dmax = float(np.abs(xa - xb).max()) if same_shape else float("inf")
    hdr = {k: (a.info[k], b.info[k]) for k in ("sfreq", "highpass", "lowpass", "custom_ref_applied")}
    hdr_equal = all(float(x) == float(y) for x, y in hdr.values())
    return dict(
        subject=new.name.split("_")[0], reference_file=show_path(ref),
        shape=list(xa.shape), reference_shape=list(xb.shape),
        channels_equal=a.ch_names == b.ch_names, header={k: [float(x), float(y)] for k, (x, y) in hdr.items()},
        header_equal=hdr_equal, orig_format=[a.orig_format, b.orig_format],
        max_abs_diff=dmax, max_abs_signal=scale, tolerance=tol,
        passed=bool(same_shape and a.ch_names == b.ch_names and hdr_equal and dmax <= tol),
    )


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR, help="BIDS root (default: GPAC_RAW_DIR)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output folder (default: GPAC_FIF_DIR; in --quick mode a temporary folder)")
    ap.add_argument("--subjects", nargs="+", default=None, help="subject IDs (default: every sub-* folder)")
    ap.add_argument("--reference", choices=["average", "linked_ear"], default="average")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS)
    ap.add_argument("--overwrite", action="store_true", help="re-make existing output files")
    ap.add_argument("--quick", action="store_true",
                    help=f"{QUICK_SUBJECT} only, written to a temporary folder and compared with --compare-dir")
    ap.add_argument("--compare-dir", type=Path, default=None,
                    help="compare each output with the same-named file here (default in --quick mode: GPAC_FIF_DIR)")
    ap.add_argument("--out", type=Path, default=None, help="JSON summary (default: <GPAC_RESULTS_DIR>/preprocess.json)")
    a = ap.parse_args(argv)

    subjects = a.subjects or ([QUICK_SUBJECT] if a.quick else all_subjects(a.raw_dir))
    compare_dir = a.compare_dir or (config.FIF_DIR if a.quick else None)
    tmp = tempfile.TemporaryDirectory(prefix="gpac_preprocess_") if (a.quick and a.out_dir is None) else None
    out_dir = Path(tmp.name) if tmp else (a.out_dir or config.FIF_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(subjects)} subject(s), reference={a.reference}", flush=True)

    t0 = time.time()
    if len(subjects) == 1 or a.n_jobs == 1:
        runs = [run_one(s, a.raw_dir, out_dir, a.reference, a.overwrite) for s in subjects]
    else:
        from joblib import Parallel, delayed
        runs = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(run_one)(s, a.raw_dir, out_dir, a.reference, a.overwrite) for s in subjects)
    for r in runs:
        print(f"  {r['subject']}: {r['status']}", flush=True)

    comparisons = []
    if compare_dir is not None:
        for s in subjects:
            new, ref = out_dir / FIF_PATTERN.format(sub=s), Path(compare_dir) / FIF_PATTERN.format(sub=s)
            if new.exists() and ref.exists() and new.resolve() != ref.resolve():
                c = compare_fif(new, ref)
                comparisons.append(c)
                print(f"  compare {s}: max |diff| {c['max_abs_diff']:.3e} (tolerance {c['tolerance']:.3e}, "
                      f"max |signal| {c['max_abs_signal']:.3e}) -> {'PASS' if c['passed'] else 'FAIL'}", flush=True)

    summary = dict(script="preprocess", mode="quick" if a.quick else "full", versions=versions(),
                   settings=dict(reference=a.reference, l_freq=preprocessing.L_FREQ, h_freq=preprocessing.H_FREQ,
                                 notch_freq=preprocessing.NOTCH_FREQ, method="fir", phase="zero"),
                   raw_dir=show_path(a.raw_dir), out_dir="<temporary>" if tmp else show_path(out_dir),
                   n_subjects=len(subjects), runs=runs, comparisons=comparisons,
                   all_passed=all(c["passed"] for c in comparisons) if comparisons else None,
                   seconds=round(time.time() - t0, 1))
    path = a.out or (config.RESULTS_DIR / "preprocess.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {show_path(path)}", flush=True)
    if tmp:
        tmp.cleanup()
    failed = any(r["status"].startswith("error") for r in runs) or any(not c["passed"] for c in comparisons)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
