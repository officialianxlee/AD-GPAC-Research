"""Submitted GPAC feature extraction: preprocessed ``.fif`` -> ``<out>/sub-XXX_gpac_features.csv``.

Per subject (``gpac.features.extract_subject``): 20-s windows (step 20 s, 2-s buffers);
one ``cmor5-0.8125`` CWT per channel over the union of the band frequency grids (30 per band); Tort-algorithm PAC
(18 phase bins) per channel and phase-amplitude pair (PAC); channel mean (GPAC matrix); 6 x 6 block means and SDs.
One row per window: 7 meta + 648 feature columns, in the stored order.

Labels come from ``participants.tsv``: AD (A) 1, HC (C) 0, every other group (FTD) -1. All recordings are extracted,
as originally; the 65 / 63 cohorts are selected downstream. ``--cwt conv`` (pywt default) made the stored
``gpac_features``; ``--cwt fft`` made the linked-ear features. The ``File`` column holds the ``.fif`` file name only.
Existing output files are skipped unless ``--overwrite`` is given.

Usage::

    python scripts/extract_gpac.py                                 # every .fif of GPAC_FIF_DIR -> GPAC_FEATURE_DIR
    python scripts/extract_gpac.py --subjects sub-001 --out-dir <folder> --n-jobs 4
    python scripts/extract_gpac.py --fif-dir <linked-ear .fif folder> --cwt fft --out-dir <folder>
    python scripts/extract_gpac.py --quick                         # sub-003, first 3 windows, temporary folder,
                                                                   # compared with GPAC_FEATURE_DIR (<= 1e-10)

Output: the CSVs and ``results/extract_gpac.json`` (run summary, versions, and the comparison in quick mode or with
``--compare-dir``).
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
from gpac import config, features  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QUICK_SUBJECT = "sub-003"
QUICK_WINDOWS = 3
CSV_PATTERN = "{sub}_gpac_features.csv"
TOL = 1e-10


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


def fif_files(fif_dir: Path) -> list[Path]:
    """Sorted ``sub-*_preprocessed_raw.fif`` (fallback: any ``*.fif``), as in the notebook's ``main``."""
    files = sorted(Path(fif_dir).glob("sub-*_preprocessed_raw.fif"))
    return files or sorted(Path(fif_dir).glob("*.fif"))


def run_one(fif: Path, label: int, out_dir: Path, cwt: str, max_windows: int | None, overwrite: bool) -> dict:
    sub = features.subject_id_from_file(fif)
    out = out_dir / CSV_PATTERN.format(sub=sub)
    if out.exists() and not overwrite:
        return dict(subject=sub, status="skipped (exists)")
    t0 = time.time()
    try:
        df = features.extract_subject(fif, label=label, cwt_method=cwt, max_windows=max_windows, file_field=fif.name)
    except Exception as e:  # noqa: BLE001  (one failing subject must not stop the others, as in the notebook)
        return dict(subject=sub, status=f"error: {type(e).__name__}: {e}")
    if df is None:
        return dict(subject=sub, status="skipped (no valid windows)")
    features.write_subject_csv(df, out_dir)
    return dict(subject=sub, label=int(label), status="processed", windows=int(len(df)),
                seconds=round(time.time() - t0, 1))


def n_windows(fif: Path) -> int:
    """Number of windows the full recording yields (header only, no extraction)."""
    import mne
    raw = mne.io.read_raw_fif(fif, preload=False, verbose="ERROR")
    return len(features.window_starts(raw.n_times, float(raw.info["sfreq"])))


def compare_csv(new: Path, ref: Path, fif: Path | None) -> dict:
    """Re-extracted CSV (read back from disk) against the stored CSV: columns, meta, features, window count."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    n = len(a)
    feat = features.feature_columns()
    meta = [c for c in config.WINDOW_META if c != "File"]   # File: the stored value is the original run's path
    cols_equal = list(a.columns) == list(b.columns)
    meta_equal = bool(a[meta].equals(b[meta].iloc[:n].reset_index(drop=True))) if cols_equal and n <= len(b) else False
    x, r = a[feat].to_numpy(), b[feat].to_numpy()[:n]
    same_nan = bool(np.array_equal(np.isnan(x), np.isnan(r)))
    d = np.abs(x - r)
    dmax = float(np.nanmax(d)) if d.size else float("nan")
    drel = float(np.nanmax(d / np.maximum(np.abs(r), 1e-300))) if d.size else float("nan")
    full_n = n_windows(fif) if fif is not None and fif.exists() else None
    out = dict(subject=new.name.split("_")[0], reference_file=show_path(ref), windows_compared=n,
               reference_windows=len(b), windows_full_recording=full_n,
               window_count_equal=None if full_n is None else full_n == len(b),
               n_feature_columns=len(feat), columns_equal=cols_equal, meta_equal=meta_equal, nan_pattern_equal=same_nan,
               max_abs_diff=dmax, max_rel_diff=drel, tolerance=TOL)
    out["passed"] = bool(cols_equal and meta_equal and same_nan and dmax <= TOL and n > 0
                         and out["window_count_equal"] is not False)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fif-dir", type=Path, default=config.FIF_DIR, help="preprocessed .fif files (default: GPAC_FIF_DIR)")
    ap.add_argument("--participants", type=Path, default=None,
                    help="participants.tsv for the labels (default: the one in GPAC_RAW_DIR)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output folder (default: GPAC_FEATURE_DIR; in --quick mode a temporary folder)")
    ap.add_argument("--subjects", nargs="+", default=None, help="subject IDs (default: every .fif file)")
    ap.add_argument("--cwt", choices=["conv", "fft"], default="conv", help="pywt.cwt method (default conv)")
    ap.add_argument("--max-windows", type=int, default=None,
                    help=f"keep only the first windows (default: all; {QUICK_WINDOWS} in --quick mode; 0 = all)")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS)
    ap.add_argument("--overwrite", action="store_true", help="re-make existing output files")
    ap.add_argument("--quick", action="store_true",
                    help=f"{QUICK_SUBJECT} only, written to a temporary folder and compared with --compare-dir")
    ap.add_argument("--compare-dir", type=Path, default=None,
                    help="compare each output with the same-named CSV here (default in --quick mode: GPAC_FEATURE_DIR)")
    ap.add_argument("--out", type=Path, default=None, help="JSON summary (default: <GPAC_RESULTS_DIR>/extract_gpac.json)")
    a = ap.parse_args(argv)

    labels = features.load_labels(a.participants or config.participants_tsv())
    files = fif_files(a.fif_dir)
    subjects = a.subjects or ([QUICK_SUBJECT] if a.quick else None)
    if subjects is not None:
        files = [f for f in files if features.subject_id_from_file(f) in set(subjects)]
    if not files:
        print(f"no .fif files found under {a.fif_dir}", file=sys.stderr)
        return 1
    max_windows = a.max_windows if a.max_windows is not None else (QUICK_WINDOWS if a.quick else None)
    max_windows = max_windows or None
    compare_dir = a.compare_dir or (config.FEATURE_DIR if a.quick else None)
    tmp = tempfile.TemporaryDirectory(prefix="gpac_extract_") if (a.quick and a.out_dir is None) else None
    out_dir = Path(tmp.name) if tmp else (a.out_dir or config.FEATURE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} recording(s), cwt={a.cwt}, max_windows={max_windows or 'all'}", flush=True)

    t0 = time.time()
    jobs = [(f, labels.get(features.subject_id_from_file(f), -1)) for f in files]
    if len(jobs) == 1 or a.n_jobs == 1:
        runs = [run_one(f, lab, out_dir, a.cwt, max_windows, a.overwrite) for f, lab in jobs]
    else:
        from joblib import Parallel, delayed
        runs = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(run_one)(f, lab, out_dir, a.cwt, max_windows, a.overwrite) for f, lab in jobs)
    for r in runs:
        print(f"  {r['subject']}: {r['status']}" + (f", {r['windows']} windows, {r['seconds']} s" if "windows" in r else ""),
              flush=True)

    comparisons = []
    if compare_dir is not None:
        for f in files:
            sub = features.subject_id_from_file(f)
            new, ref = out_dir / CSV_PATTERN.format(sub=sub), Path(compare_dir) / CSV_PATTERN.format(sub=sub)
            if new.exists() and ref.exists() and new.resolve() != ref.resolve():
                c = compare_csv(new, ref, f)
                comparisons.append(c)
                print(f"  compare {sub}: {c['windows_compared']} window(s), max |diff| {c['max_abs_diff']:.3e}, "
                      f"max rel {c['max_rel_diff']:.3e}, columns {c['columns_equal']}, meta {c['meta_equal']}, "
                      f"window count {c['windows_full_recording']} vs {c['reference_windows']} "
                      f"-> {'PASS' if c['passed'] else 'FAIL'}", flush=True)

    summary = dict(script="extract_gpac", mode="quick" if a.quick else "full", versions=versions(),
                   settings=dict(cwt_method=a.cwt, max_windows=max_windows, params=features.GpacParams().__dict__),
                   fif_dir=show_path(a.fif_dir), out_dir="<temporary>" if tmp else show_path(out_dir),
                   n_recordings=len(files), runs=runs, comparisons=comparisons,
                   all_passed=all(c["passed"] for c in comparisons) if comparisons else None,
                   seconds=round(time.time() - t0, 1))
    path = a.out or (config.RESULTS_DIR / "extract_gpac.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {show_path(path)}", flush=True)
    if tmp:
        tmp.cleanup()
    failed = any(r["status"].startswith("error") for r in runs) or any(not c["passed"] for c in comparisons)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
