"""Matched-bandwidth PAC extraction: preprocessed ``.fif`` -> R3-MI, R3-Z and the PAC-parameter variants.

Three passes (``--kinds``; each reads the ``.fif`` once and filters it once):

``r3``    R3-MI and R3-Z (``gpac.matched_bandwidth.extract_subject``): frequency-domain Gaussian filters, phase
          half-width f/10, amplitude half-width = phase frequency, Tort algorithm (18 bins) at 500 Hz, NaN where
          f_amp < 2 f_phase; R3-Z = MI z-scored against 50 circular-shift surrogates (observed and surrogate MI at
          100 Hz, shifts drawn once per subject from ``default_rng(42)``). Writes ``<out>/mi`` and ``<out>/z``.
``base``  variants P0 (= R3-MI), B12, B24 (12 / 24 phase bins) and LOG (geometric 6 x 6 block edges), 20-s windows
          (``gpac.matched_bandwidth.extract_variants(mode="base")``). Writes ``<out>/variants/{P0,B12,B24,LOG}``.
``w10``   variant W10: 10-s windows, 10-s step, 18 bins (``mode="w10"``). Writes ``<out>/variants/W10``.

Every pass gives one CSV per subject: Subject, Label, WinIdx, StartSec + 648 feature columns in the submitted order
(blocks without a valid cell are NaN: 90 columns, 88 for LOG). Subjects and labels: AD (1) and HC (0) of
``participants.tsv`` (65 for ds004504; FTD is not extracted), or, if that file is absent, the labels in the
submitted feature CSVs, as the original scripts did. Existing outputs are skipped unless ``--overwrite``.

Runtime: about 1.5-2 min per 20-s window and subject on one core for ``r3`` or ``base`` (the original passes took
15-21 h on 20 workers for 65 subjects). The stored CSVs are the reference; re-extraction is for transparency.

Usage::

    python scripts/extract_matched_bandwidth.py                          # every pass, 65 subjects -> GPAC_MB_DIR
    python scripts/extract_matched_bandwidth.py --kinds r3 --subjects sub-001 sub-002 --n-jobs 4
    python scripts/extract_matched_bandwidth.py --quick                  # sub-003, first 2 windows of every pass,
                                                                         # temporary folder, compared with GPAC_MB_DIR
    python scripts/extract_matched_bandwidth.py --quick --compare-mi-dir <R3-MI folder> --compare-z-dir <R3-Z folder> \
        --compare-variants-dir <folder with P0/ B12/ B24/ LOG/ W10/>

Output: the CSVs and ``results/extract_matched_bandwidth.json`` (run summary, versions and, in quick mode or with a
``--compare-*`` folder, the comparison of every output with the stored CSV).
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
from gpac import matched_bandwidth as mb  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QUICK_SUBJECT = "sub-003"
QUICK_WINDOWS = 2
CSV_PATTERN = "{sub}_gpac_features.csv"
META = ["Subject", "Label", "WinIdx", "StartSec"]
TOL = 1e-10

# pass -> (outputs, window length s, window step s); outputs are folder names relative to the output root
KINDS = {
    "r3": (("mi", "z"), 20.0, 20.0),
    "base": (("variants/P0", "variants/B12", "variants/B24", "variants/LOG"), 20.0, 20.0),
    "w10": (("variants/W10",), 10.0, 10.0),
}
# expected number of all-NaN feature columns (blocks with no cell where f_amp >= 2 f_phase)
EXPECTED_NAN_COLUMNS = {"mi": 90, "z": 90, "variants/P0": 90, "variants/B12": 90, "variants/B24": 90,
                        "variants/LOG": 88, "variants/W10": 90}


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


def subject_labels(participants: Path | None) -> tuple[dict[str, int], str]:
    """AD (1) / HC (0) labels: ``participants.tsv`` if present, else the submitted feature CSVs (``Label`` in {0, 1}).

    The original scripts (``pac_r3._labels``) read the first row of every ``gpac_features`` CSV; both sources give the
    same 65 subjects for ds004504.
    """
    tsv = participants or config.participants_tsv()
    if Path(tsv).exists():
        return {s: l for s, l in sorted(features.load_labels(tsv).items()) if l in (0, 1)}, "participants.tsv"
    labels = {}
    for f in sorted(config.FEATURE_DIR.glob("sub-*_gpac_features.csv")):
        d = pd.read_csv(f, usecols=["Subject", "Label"], nrows=1)
        if int(d.Label[0]) in (0, 1):
            labels[d.Subject[0]] = int(d.Label[0])
    return labels, "submitted feature CSVs"


def fif_path(fif_dir: Path, sub: str) -> Path:
    return Path(fif_dir) / f"{sub}_preprocessed_raw.fif"


def n_windows(fif: Path, window_sec: float, step_sec: float, buffer_sec: float = 2.0) -> int:
    """Windows the full recording yields, from the header only (same start rule as the extraction)."""
    import mne
    raw = mne.io.read_raw_fif(fif, preload=False, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    win, step, buf = (int(round(x * fs)) for x in (window_sec, step_sec, buffer_sec))
    return len(range(buf, raw.n_times - win - buf + 1, step))


def run_one(kind: str, sub: str, label: int, fif: Path, out_root: Path, max_windows: int | None,
            overwrite: bool) -> dict:
    """One pass for one subject: extract, write the CSVs (skipped if they all exist), return a run record."""
    outs = KINDS[kind][0]
    targets = [out_root / o / CSV_PATTERN.format(sub=sub) for o in outs]
    if all(t.exists() for t in targets) and not overwrite:
        return dict(kind=kind, subject=sub, status="skipped (exists)")
    t0 = time.time()
    try:
        if kind == "r3":
            df_mi, df_z = mb.extract_subject(fif, label, with_z=True, max_windows=max_windows, subject=sub)
            dfs = {"mi": df_mi, "z": df_z}
        else:
            got = mb.extract_variants(fif, label, mode=kind, max_windows=max_windows, subject=sub)
            dfs = {f"variants/{v}": df for v, df in got.items()}
    except Exception as e:  # noqa: BLE001  (one failing subject must not stop the others)
        return dict(kind=kind, subject=sub, status=f"error: {type(e).__name__}: {e}")
    for o in outs:
        mb.write_csv(dfs[o], out_root / o)
    return dict(kind=kind, subject=sub, label=int(label), status="processed", windows=int(len(dfs[outs[0]])),
                seconds=round(time.time() - t0, 1))


def compare_csv(new: Path, ref: Path, output: str, full_windows: int | None) -> dict:
    """Re-extracted CSV (read back from disk) against the stored CSV over the re-extracted windows."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    n = len(a)
    feat = [c for c in a.columns if c not in META]
    cols_equal = list(a.columns) == list(b.columns)
    ok_rows = n <= len(b)
    meta_equal = bool(cols_equal and ok_rows and a[META].equals(b[META].iloc[:n].reset_index(drop=True)))
    x = a[feat].to_numpy(dtype=float)
    r = b[feat].to_numpy(dtype=float)[:n] if cols_equal and ok_rows else np.full_like(x, np.nan)
    same_nan = bool(np.array_equal(np.isnan(x), np.isnan(r)))
    d = np.abs(x - r)
    finite = np.isfinite(d)
    dmax = float(d[finite].max()) if finite.any() else float("nan")
    drel = float((d[finite] / np.maximum(np.abs(r[finite]), 1e-300)).max()) if finite.any() else float("nan")
    nan_cols = int(np.isnan(x).all(axis=0).sum())
    out = dict(output=output, subject=new.name.split("_")[0], reference_file=show_path(ref), windows_compared=n,
               reference_windows=len(b), windows_full_recording=full_windows,
               window_count_equal=None if full_windows is None else full_windows == len(b),
               n_feature_columns=len(feat), all_nan_columns=nan_cols,
               all_nan_columns_expected=EXPECTED_NAN_COLUMNS[output], columns_equal=cols_equal, meta_equal=meta_equal,
               nan_pattern_equal=same_nan, n_finite_values=int(finite.sum()), max_abs_diff=dmax, max_rel_diff=drel,
               tolerance=TOL)
    out["passed"] = bool(cols_equal and meta_equal and same_nan and n > 0 and finite.any() and dmax <= TOL
                         and nan_cols == EXPECTED_NAN_COLUMNS[output] and out["window_count_equal"] is not False)
    return out


def p0_equals_mi(out_root: Path, sub: str) -> dict | None:
    """P0 (variant pass) and R3-MI (r3 pass) are the same quantity: check the two re-extracted files agree exactly."""
    p0, mi = out_root / "variants/P0" / CSV_PATTERN.format(sub=sub), out_root / "mi" / CSV_PATTERN.format(sub=sub)
    if not (p0.exists() and mi.exists()):
        return None
    a, b = pd.read_csv(p0), pd.read_csv(mi)
    n = min(len(a), len(b))
    a, b = a.iloc[:n].reset_index(drop=True), b.iloc[:n].reset_index(drop=True)
    feat = [c for c in a.columns if c not in META]
    x, y = a[feat].to_numpy(dtype=float), b[feat].to_numpy(dtype=float)
    same_nan = bool(np.array_equal(np.isnan(x), np.isnan(y)))
    d = np.abs(x - y)
    dmax = float(np.nanmax(d)) if np.isfinite(d).any() else float("nan")
    return dict(subject=sub, windows_compared=n, columns_equal=list(a.columns) == list(b.columns),
                meta_equal=bool(a[META].equals(b[META])), nan_pattern_equal=same_nan, max_abs_diff=dmax,
                passed=bool(list(a.columns) == list(b.columns) and a[META].equals(b[META]) and same_nan and dmax == 0.0))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kinds", default="r3,base,w10", help="comma-separated passes: r3, base, w10 (default: all)")
    ap.add_argument("--fif-dir", type=Path, default=config.FIF_DIR, help="preprocessed .fif files (default: GPAC_FIF_DIR)")
    ap.add_argument("--participants", type=Path, default=None,
                    help="participants.tsv for the labels (default: the one in GPAC_RAW_DIR)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output root with mi/, z/, variants/ (default: GPAC_MB_DIR; in --quick mode a temporary folder)")
    ap.add_argument("--subjects", nargs="+", default=None, help="subject IDs (default: every AD/HC subject)")
    ap.add_argument("--max-windows", type=int, default=None,
                    help=f"keep only the first windows (default: all; {QUICK_WINDOWS} in --quick mode; 0 = all)")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS, help="parallel (pass, subject) jobs")
    ap.add_argument("--overwrite", action="store_true", help="re-make existing output files")
    ap.add_argument("--quick", action="store_true",
                    help=f"{QUICK_SUBJECT} only, first {QUICK_WINDOWS} windows, temporary folder, compared with GPAC_MB_DIR")
    ap.add_argument("--compare-mi-dir", type=Path, default=None, help="stored R3-MI CSVs (default in --quick: <GPAC_MB_DIR>/mi)")
    ap.add_argument("--compare-z-dir", type=Path, default=None, help="stored R3-Z CSVs (default in --quick: <GPAC_MB_DIR>/z)")
    ap.add_argument("--compare-variants-dir", type=Path, default=None,
                    help="folder with stored P0/ B12/ B24/ LOG/ W10/ (default in --quick: <GPAC_MB_DIR>/variants)")
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON summary (default: <GPAC_RESULTS_DIR>/extract_matched_bandwidth.json)")
    a = ap.parse_args(argv)

    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        ap.error(f"unknown pass(es) {bad}; choose from {list(KINDS)}")
    labels, label_source = subject_labels(a.participants)
    subjects = a.subjects or ([QUICK_SUBJECT] if a.quick else sorted(labels))
    missing = [s for s in subjects if s not in labels or not fif_path(a.fif_dir, s).exists()]
    if missing:
        print(f"no AD/HC label or no .fif for {missing}", file=sys.stderr)
        return 1
    if a.subjects is None and not a.quick and len(subjects) != 65:
        print(f"note: {len(subjects)} AD/HC subjects (65 expected for ds004504)", flush=True)
    max_windows = a.max_windows if a.max_windows is not None else (QUICK_WINDOWS if a.quick else None)
    max_windows = max_windows or None

    compare = {}
    for out, given, default in (("mi", a.compare_mi_dir, config.MB_DIR / "mi"),
                                ("z", a.compare_z_dir, config.MB_DIR / "z")):
        compare[out] = given or (default if a.quick else None)
    vroot = a.compare_variants_dir or (config.MB_DIR / "variants" if a.quick else None)
    for v in ("P0", "B12", "B24", "LOG", "W10"):
        compare[f"variants/{v}"] = Path(vroot) / v if vroot is not None else None

    tmp = tempfile.TemporaryDirectory(prefix="gpac_mb_") if (a.quick and a.out_dir is None) else None
    out_root = Path(tmp.name) if tmp else (a.out_dir or config.MB_DIR)
    print(f"{len(subjects)} subject(s), passes {kinds}, max_windows={max_windows or 'all'}, labels from {label_source}",
          flush=True)

    t0 = time.time()
    jobs = [(k, s, labels[s], fif_path(a.fif_dir, s)) for k in kinds for s in subjects]
    if len(jobs) == 1 or a.n_jobs == 1:
        runs = [run_one(k, s, lab, f, out_root, max_windows, a.overwrite) for k, s, lab, f in jobs]
    else:
        from joblib import Parallel, delayed
        runs = Parallel(n_jobs=min(a.n_jobs, len(jobs)), verbose=5)(
            delayed(run_one)(k, s, lab, f, out_root, max_windows, a.overwrite) for k, s, lab, f in jobs)
    for r in runs:
        print(f"  {r['kind']} {r['subject']}: {r['status']}"
              + (f", {r['windows']} windows, {r['seconds']} s" if "windows" in r else ""), flush=True)

    comparisons, p0_checks = [], []
    for k in kinds:
        outs, win_s, step_s = KINDS[k]
        for s in subjects:
            full_n = n_windows(fif_path(a.fif_dir, s), win_s, step_s)
            for o in outs:
                if compare.get(o) is None:
                    continue
                new, ref = out_root / o / CSV_PATTERN.format(sub=s), Path(compare[o]) / CSV_PATTERN.format(sub=s)
                if not (new.exists() and ref.exists()) or new.resolve() == ref.resolve():
                    continue
                c = compare_csv(new, ref, o, full_n)
                comparisons.append(c)
                print(f"  compare {o} {s}: {c['windows_compared']} window(s), max |diff| {c['max_abs_diff']:.3e}, "
                      f"max rel {c['max_rel_diff']:.3e}, NaN pattern {c['nan_pattern_equal']}, all-NaN columns "
                      f"{c['all_nan_columns']}/{c['all_nan_columns_expected']}, columns {c['columns_equal']}, "
                      f"meta {c['meta_equal']}, window count {c['windows_full_recording']} vs {c['reference_windows']} "
                      f"-> {'PASS' if c['passed'] else 'FAIL'}", flush=True)
    if "r3" in kinds and "base" in kinds:
        for s in subjects:
            c = p0_equals_mi(out_root, s)
            if c is not None:
                p0_checks.append(c)
                print(f"  P0 == R3-MI {s}: max |diff| {c['max_abs_diff']:.3e}, NaN pattern {c['nan_pattern_equal']} "
                      f"-> {'PASS' if c['passed'] else 'FAIL'}", flush=True)

    checks = comparisons + p0_checks
    summary = dict(script="extract_matched_bandwidth", mode="quick" if a.quick else "full", versions=versions(),
                   settings=dict(kinds=kinds, max_windows=max_windows, n_bins=mb.N_BINS, n_surrogates=mb.N_SURR,
                                 surrogate_seed=mb.SURR_SEED, decimation=mb.DECIM, amp_over_phase=mb.AMP_OVER_PHASE,
                                 phase_halfwidth_ratio=mb.PHASE_HW_RATIO, variant_modes=mb.VARIANT_MODES,
                                 label_source=label_source),
                   fif_dir=show_path(a.fif_dir), out_dir="<temporary>" if tmp else show_path(out_root),
                   compare_dirs={o: show_path(p) for o, p in compare.items() if p is not None},
                   subjects=subjects, runs=runs, comparisons=comparisons, p0_equals_mi=p0_checks,
                   all_passed=all(c["passed"] for c in checks) if checks else None,
                   seconds=round(time.time() - t0, 1))
    path = a.out or (config.RESULTS_DIR / "extract_matched_bandwidth.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {show_path(path)}", flush=True)
    if tmp:
        tmp.cleanup()
    failed = any(r["status"].startswith("error") for r in runs) or any(not c["passed"] for c in checks)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
