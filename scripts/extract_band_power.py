"""Per-channel relative band power on the GPAC windows: preprocessed ``.fif`` -> ``<out>/sub-XXX_band_power.csv``.

Per subject (``gpac.band_power.extract_subject``): the
same 20-s windows and 2-s buffers as the GPAC extraction; per channel the Welch PSD of the central 20 s (4-s Hann
segments); relative power of each band = band power / power in 1-45 Hz (bands half-open ``[lo, hi)``, Gamma
including 45 Hz). One row per window: ``Subject, Label, WinIdx, StartSec`` then ``<channel>__relpow_<Band>``
(19 channels x 5 bands, channel-major). This is the spectral covariate of the band-power-adjusted odds ratio.

As originally, only AD (label 1) and HC (label 0) recordings are processed (``--all-groups`` adds the others with label
-1). Labels come from ``participants.tsv``. Existing output files are skipped unless ``--overwrite`` is given.

Default output folder: ``GPAC_POWER_DIR`` if set, else ``band_power/`` under the repository root. Read the files back
with ``gpac.band_power.load_relpow(<folder>, pattern="sub-*_band_power.csv")``.

Usage::

    python scripts/extract_band_power.py                           # 65 AD/HC recordings of GPAC_FIF_DIR
    python scripts/extract_band_power.py --subjects sub-001 sub-002 --out-dir <folder>
    python scripts/extract_band_power.py --quick --compare-dir <folder> --compare-pattern "{sub}_channel_pac.csv"
                                                                   # sub-003 (all windows) into a temporary folder,
                                                                   # compared with an earlier per-channel file

Output: the CSVs and ``results/extract_band_power.json`` (run summary, versions, and the comparison when a
comparison file is found).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP)
from gpac import band_power, config, features  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QUICK_SUBJECT = "sub-003"
CSV_PATTERN = "{sub}_band_power.csv"
META = ["Subject", "Label", "WinIdx", "StartSec"]
TOL = 1e-12


def default_power_dir() -> Path:
    """``config.POWER_DIR`` when the core defines it, else ``GPAC_POWER_DIR`` or ``<repo>/band_power``."""
    if hasattr(config, "POWER_DIR"):
        return Path(config.POWER_DIR)
    value = os.environ.get("GPAC_POWER_DIR")
    return Path(value) if value else config.REPO_ROOT / "band_power"


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    """Versions of the imported modules (``__version__``; package metadata can disagree with the installed code)."""
    import importlib
    out = dict(python=sys.version.split()[0])
    for mod in ("numpy", "sklearn", "pywt", "mne", "scipy"):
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


def run_one(fif: Path, label: int, out_dir: Path, overwrite: bool, max_windows: int | None = None) -> dict:
    sub = features.subject_id_from_file(fif)
    out = out_dir / CSV_PATTERN.format(sub=sub)
    if out.exists() and not overwrite:
        return dict(subject=sub, status="skipped (exists)")
    t0 = time.time()
    try:
        df = band_power.extract_subject(fif, label, max_windows=max_windows or None, subject=sub)
    except Exception as e:  # noqa: BLE001
        return dict(subject=sub, status=f"error: {type(e).__name__}: {e}")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return dict(subject=sub, label=int(label), status="processed", windows=int(len(df)),
                seconds=round(time.time() - t0, 1))


def compare_csv(new: Path, ref: Path) -> dict:
    """Relative-power columns (names, order, values) and window meta against an earlier file (read back from disk)."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    ca = [c for c in a.columns if "__relpow_" in c]
    cb = [c for c in b.columns if "__relpow_" in c]
    cols_equal = ca == cb
    rows_equal = len(a) == len(b)
    meta_equal = bool(rows_equal and a[META].equals(b[META]))
    if cols_equal and rows_equal:
        d = np.abs(a[ca].to_numpy() - b[cb].to_numpy())
        dmax = float(d.max())
        drel = float((d / np.maximum(np.abs(b[cb].to_numpy()), 1e-300)).max())
    else:
        dmax = drel = float("inf")
    return dict(subject=new.name.split("_")[0], reference_file=show_path(ref), windows=len(a), reference_windows=len(b),
                n_relpow_columns=len(ca), reference_relpow_columns=len(cb), relpow_columns_equal=cols_equal,
                meta_equal=meta_equal, max_abs_diff=dmax, max_rel_diff=drel, tolerance=TOL,
                passed=bool(cols_equal and meta_equal and dmax <= TOL))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fif-dir", type=Path, default=config.FIF_DIR, help="preprocessed .fif files (default: GPAC_FIF_DIR)")
    ap.add_argument("--participants", type=Path, default=None,
                    help="participants.tsv for the labels (default: the one in GPAC_RAW_DIR)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output folder (default: GPAC_POWER_DIR or band_power/; in --quick mode a temporary folder)")
    ap.add_argument("--subjects", nargs="+", default=None, help="subject IDs (default: every AD/HC recording)")
    ap.add_argument("--all-groups", action="store_true", help="also process recordings that are neither AD nor HC")
    ap.add_argument("--max-windows", type=int, default=None, help="keep only the first windows (default: all)")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS)
    ap.add_argument("--overwrite", action="store_true", help="re-make existing output files")
    ap.add_argument("--quick", action="store_true",
                    help=f"{QUICK_SUBJECT} only, written to a temporary folder and compared with --compare-dir")
    ap.add_argument("--compare-dir", type=Path, default=None,
                    help="compare each output with a file here (default in --quick mode: the default output folder)")
    ap.add_argument("--compare-pattern", default=CSV_PATTERN,
                    help="file name of the comparison file, with {sub} for the subject (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON summary (default: <GPAC_RESULTS_DIR>/extract_band_power.json)")
    a = ap.parse_args(argv)

    labels = features.load_labels(a.participants or config.participants_tsv())
    files = sorted(Path(a.fif_dir).glob("sub-*_preprocessed_raw.fif"))
    jobs = [(f, labels.get(features.subject_id_from_file(f), -1)) for f in files]
    if not a.all_groups:
        jobs = [(f, lab) for f, lab in jobs if lab in (0, 1)]
    subjects = a.subjects or ([QUICK_SUBJECT] if a.quick else None)
    if subjects is not None:
        jobs = [(f, lab) for f, lab in jobs if features.subject_id_from_file(f) in set(subjects)]
    if not jobs:
        print(f"no matching .fif files under {a.fif_dir}", file=sys.stderr)
        return 1
    compare_dir = a.compare_dir or (default_power_dir() if a.quick else None)
    tmp = tempfile.TemporaryDirectory(prefix="gpac_power_") if (a.quick and a.out_dir is None) else None
    out_dir = Path(tmp.name) if tmp else (a.out_dir or default_power_dir())
    print(f"{len(jobs)} recording(s)", flush=True)

    t0 = time.time()
    if len(jobs) == 1 or a.n_jobs == 1:
        runs = [run_one(f, lab, out_dir, a.overwrite, a.max_windows) for f, lab in jobs]
    else:
        from joblib import Parallel, delayed
        runs = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(run_one)(f, lab, out_dir, a.overwrite, a.max_windows) for f, lab in jobs)
    for r in runs:
        print(f"  {r['subject']}: {r['status']}" + (f", {r['windows']} windows" if "windows" in r else ""), flush=True)

    comparisons = []
    if compare_dir is not None:
        for f, _ in jobs:
            sub = features.subject_id_from_file(f)
            new, ref = out_dir / CSV_PATTERN.format(sub=sub), Path(compare_dir) / a.compare_pattern.format(sub=sub)
            if new.exists() and ref.exists() and new.resolve() != ref.resolve():
                c = compare_csv(new, ref)
                comparisons.append(c)
                print(f"  compare {sub}: {c['windows']} windows, {c['n_relpow_columns']} relpow columns, "
                      f"max |diff| {c['max_abs_diff']:.3e}, max rel {c['max_rel_diff']:.3e}, "
                      f"columns {c['relpow_columns_equal']}, meta {c['meta_equal']} "
                      f"-> {'PASS' if c['passed'] else 'FAIL'}", flush=True)
            elif a.quick:
                print(f"  compare {sub}: no comparison file {show_path(ref)}", flush=True)

    summary = dict(script="extract_band_power", mode="quick" if a.quick else "full", versions=versions(),
                   settings=dict(welch_segment_s=4.0, window="hann", normalisation_hz=[1.0, 45.0],
                                 bands=config.BANDS, max_windows=a.max_windows or None),
                   fif_dir=show_path(a.fif_dir), out_dir="<temporary>" if tmp else show_path(out_dir),
                   n_recordings=len(jobs), runs=runs, comparisons=comparisons,
                   all_passed=all(c["passed"] for c in comparisons) if comparisons else None,
                   seconds=round(time.time() - t0, 1))
    path = a.out or (config.RESULTS_DIR / "extract_band_power.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {show_path(path)}", flush=True)
    if tmp:
        tmp.cleanup()
    failed = any(r["status"].startswith("error") for r in runs) or any(not c["passed"] for c in comparisons)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
