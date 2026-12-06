"""Group statistics on the 63-subject development cohort.

* **Table I**: 18 Mann-Whitney tests (9 phase-amplitude pairs x strength / variability), subject medians and subject
  means of the window-level submitted GPAC features; rank-biserial r with a bootstrap 95% CI (2000 resamples, seed
  42), Holm and Benjamini-Hochberg adjustment across the 18 tests.
* **S1**: Delta-Alpha strength odds ratio adjusted for sex and age (likelihood-ratio test vs sex + age), on the
  submitted features and on the matched-bandwidth R3-MI features.
* **S2**: Delta-Alpha strength odds ratio adjusted for Delta and Alpha relative band power (likelihood-ratio test vs
  the power-only model).
* **S3**: Delta-Alpha strength test on the surrogate-normalised matched-bandwidth features (R3-Z).

Usage::

    python scripts/run_group_stats.py                       # all sections; inputs from gpac.config defaults
    python scripts/run_group_stats.py --only table,S2
    python scripts/run_group_stats.py --mi-dir <R3-MI csv dir> --z-dir <R3-Z csv dir> --band-power-dir <relpow dir>

Inputs (a section whose input folder is missing is skipped with a message):

* submitted GPAC features: ``GPAC_FEATURE_DIR`` (default ``gpac_features/``)
* R3-MI / R3-Z features (``scripts/extract_matched_bandwidth.py``): ``--mi-dir`` / ``--z-dir``
  (default ``$GPAC_MB_DIR/mi`` and ``$GPAC_MB_DIR/z``)
* relative band power: ``--band-power-dir`` with per-subject CSVs holding ``<channel>__relpow_<Band>`` columns
  (``scripts/extract_band_power.py``); if not given, band power is computed from the preprocessed ``.fif`` files
  in ``GPAC_FIF_DIR`` with :mod:`gpac.band_power` (same windows and Welch settings; the stored relpow files give the
  reference S2 values bit for bit, the recomputed power agrees to ~1e-15 relative)
* demographics: BIDS ``participants.tsv`` in ``GPAC_RAW_DIR``

There are no seed sweeps here, so ``--quick`` is accepted for a uniform interface and changes nothing.
Output: ``results/run_group_stats.json``.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP before numpy is imported)
from gpac import config, data, stats  # noqa: E402

import pandas as pd  # noqa: E402

SECTIONS = ("table", "S1", "S2", "S3")


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    """Versions of the modules actually imported at run time."""
    import importlib
    out = dict(python=platform.python_version())
    for mod in ("numpy", "scipy", "pandas", "sklearn", "pywt", "mne"):
        try:
            out[mod] = importlib.import_module(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def show_path(p: Path) -> str:
    """Repo-relative path when inside the repository, otherwise the folder name only (no user-specific paths)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return f"<external>/{p.name}"


def has_features(d: Path) -> bool:
    return Path(d).is_dir() and any(Path(d).glob("sub-*_gpac_features.csv"))


def cohort63_subjects(feature_dir: Path):
    """``(W, X63, y63)``: all windows plus the 63-subject subject-median matrix (NaN blocks dropped over all windows,
    as in the original loader, before the hold-out subjects are removed)."""
    W, X, y = data.load_subjects(feature_dir, how="median", drop_nan=True)
    X63, y63 = data.cohort63(X, y)
    return W, X63, y63


# ------------------------------------------------------------------------------------------------ sections
def run_table(feature_dir: Path) -> dict:
    """Table I on the 63 subjects, median and mean aggregation (rows in pair order, strength first)."""
    W = data.load_windows(feature_dir)
    W63 = data.windows63(W)
    out = {}
    for how in ("median", "mean"):
        X, y = data.aggregate(W63, how)
        assert len(y) == 63 and int(y.sum()) == 35, (len(y), int(y.sum()))
        out[how] = stats.effect_table(X, y).to_dict(orient="records")
    return out


def run_s1(feature_sets: dict[str, Path], participants: Path) -> dict:
    demo = stats.load_participants(participants)
    out = {}
    for name, d in feature_sets.items():
        if not has_features(d):
            print(f"  S1 [{name}]: skipped, no feature files in {show_path(d)}", flush=True)
            continue
        _, X, y = cohort63_subjects(d)
        out[name] = stats.sex_age_adjustment(X, y, demo, "Delta_Alpha")
    return out


def band_power_from_fif(subjects, labels, fif_dir: Path) -> pd.DataFrame:
    """Window-level relative band power of the given subjects computed from their preprocessed ``.fif`` files."""
    import mne
    from gpac import band_power
    mne.set_log_level("WARNING")  # silence the per-file pick_types() legacy note
    frames = []
    for s in subjects:
        f = Path(fif_dir) / f"{s}_preprocessed_raw.fif"
        if not f.exists():
            raise FileNotFoundError(f"missing {show_path(f)}")
        frames.append(band_power.extract_subject(f, int(labels[s]), subject=s))
    return pd.concat(frames, ignore_index=True)


def run_s2(feature_dir: Path, power_dir: Path | None, power_pattern: str, fif_dir: Path) -> dict:
    from gpac import band_power
    _, X, y = cohort63_subjects(feature_dir)
    if power_dir is not None:
        if not Path(power_dir).is_dir() or not any(Path(power_dir).glob(power_pattern)):
            raise FileNotFoundError(f"no {power_pattern} files in {show_path(power_dir)}")
        win = band_power.load_relpow(power_dir, power_pattern)
        source = dict(kind="stored relative band power", dir=show_path(power_dir), pattern=power_pattern)
    else:
        win = band_power_from_fif(list(X.index), y, fif_dir)
        source = dict(kind="computed from .fif (gpac.band_power)", dir=show_path(fif_dir))
    bp = band_power.subject_band_power(win)
    r = stats.power_adjustment(X, y, bp, pair="Delta_Alpha", phase_band="Delta", amp_band="Alpha")
    r["band_power_source"] = source
    return r


def run_s3(z_dir: Path) -> dict:
    _, X, y = cohort63_subjects(z_dir)
    return stats.strength_test(X, y, "Delta_Alpha")


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(SECTIONS), help=f"comma-separated subset of {', '.join(SECTIONS)}")
    ap.add_argument("--feature-dir", type=Path, default=config.FEATURE_DIR, help="submitted GPAC features")
    ap.add_argument("--mi-dir", type=Path, default=config.MB_DIR / "mi", help="R3-MI features (S1)")
    ap.add_argument("--z-dir", type=Path, default=config.MB_DIR / "z", help="R3-Z features (S3)")
    ap.add_argument("--band-power-dir", type=Path, default=None,
                    help="per-subject relpow CSVs (S2); default: compute from the .fif files")
    ap.add_argument("--band-power-pattern", default="sub-*.csv", help="glob of the relpow files in --band-power-dir")
    ap.add_argument("--fif-dir", type=Path, default=config.FIF_DIR, help="preprocessed .fif files (S2 fallback)")
    ap.add_argument("--participants", type=Path, default=None, help="BIDS participants.tsv (S1)")
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default results/run_group_stats.json)")
    ap.add_argument("--quick", action="store_true", help="accepted for a uniform interface; no seed sweeps here")
    a = ap.parse_args(argv)

    only = [s.strip() for s in a.only.split(",") if s.strip()]
    bad = [s for s in only if s not in SECTIONS]
    if bad:
        ap.error(f"unknown section(s) {bad}; choose from {SECTIONS}")
    participants = a.participants or config.participants_tsv()
    out_path = a.out or (config.RESULTS_DIR / "run_group_stats.json")

    res = dict(script="run_group_stats", versions=versions(), cohort=dict(n=63, hold_out=list(config.HOLD_OUT)),
               seed=config.SEED, n_boot=config.N_BOOT, inputs={}, skipped={})
    t0 = time.time()

    if "table" in only:
        if has_features(a.feature_dir):
            res["inputs"]["features"] = show_path(a.feature_dir)
            tab = run_table(a.feature_dir)
            res["table_I_median"], res["table_I_mean"] = tab["median"], tab["mean"]
            for how in ("median", "mean"):
                da = next(r for r in tab[how] if r["pair"] == "Delta_Alpha" and r["summary"] == "strength")
                print(f"Table I ({how}): Delta_Alpha strength r_rb {da['r_rb']:.4f} "
                      f"[{da['r_rb_lo']:.4f}, {da['r_rb_hi']:.4f}], p {da['p']:.3g}, Holm {da['p_holm']:.3g}, "
                      f"BH {da['p_bh']:.3g}", flush=True)
        else:
            res["skipped"]["table"] = f"no feature files in {show_path(a.feature_dir)}"

    if "S1" in only:
        if not Path(participants).exists():
            res["skipped"]["S1"] = f"participants table absent: {show_path(participants)}"
        else:
            res["inputs"]["participants"] = show_path(participants)
            res["inputs"]["R3-MI"] = show_path(a.mi_dir)
            s1 = run_s1({"submitted": a.feature_dir, "R3-MI": a.mi_dir}, participants)
            if s1:
                res["S1_sex_age"] = s1
                for name, r in s1.items():
                    ad = r["adjusted"]
                    print(f"S1 [{name}]: adjusted OR/SD {ad['or_per_sd']:.4f} [{ad['ci'][0]:.3f}, {ad['ci'][1]:.3f}], "
                          f"LR p {ad['p']:.3g}", flush=True)
            missing = [n for n in ("submitted", "R3-MI") if n not in s1]
            if missing:
                res["skipped"]["S1"] = f"feature sets absent: {missing}"

    if "S2" in only:
        if not has_features(a.feature_dir):
            res["skipped"]["S2"] = f"no feature files in {show_path(a.feature_dir)}"
        elif a.band_power_dir is None and not Path(a.fif_dir).is_dir():
            res["skipped"]["S2"] = f"no --band-power-dir and no .fif folder {show_path(a.fif_dir)}"
        else:
            try:
                r = run_s2(a.feature_dir, a.band_power_dir, a.band_power_pattern, a.fif_dir)
                res["S2_band_power"] = r
                print(f"S2: OR/SD {r['or_per_sd']:.4f} [{r['or_ci'][0]:.3f}, {r['or_ci'][1]:.3f}], "
                      f"LR p {r['lr_p']:.4g} ({r['band_power_source']['kind']})", flush=True)
            except FileNotFoundError as e:
                res["skipped"]["S2"] = str(e)

    if "S3" in only:
        if has_features(a.z_dir):
            res["inputs"]["R3-Z"] = show_path(a.z_dir)
            r = run_s3(a.z_dir)
            res["S3_r3z"] = r
            print(f"S3 (R3-Z): Delta_Alpha strength p {r['p']:.4g}, r_rb {r['r_rb']:.4f} "
                  f"[{r['r_ci'][0]:.4f}, {r['r_ci'][1]:.4f}]", flush=True)
        else:
            res["skipped"]["S3"] = f"no feature files in {show_path(a.z_dir)}"

    for k, v in res["skipped"].items():
        print(f"skipped {k}: {v}", flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {show_path(out_path)} ({res['elapsed_s']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
