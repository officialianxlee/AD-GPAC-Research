"""Reproduction checks of key reference values (exact: AUCs to 1e-12).

Run as a script (recommended)::

    python tests/test_reproduction.py                 # quick mode: every check, check 1 on its first 3 folds
    python tests/test_reproduction.py --full          # check 1 on all 63 LOSO folds (~8.5 min with 4 workers)
    python tests/test_reproduction.py --only 2,4      # selected checks
    python tests/test_reproduction.py --full --only 1 --folds 0:32 --cache <dir>   # check 1 in chunks

or with ``python -m pytest tests/test_reproduction.py`` (options then come from the environment variables
``GPAC_TEST_FULL=1``, ``GPAC_TEST_CACHE``, ``GPAC_GRID_CSV``, ``GPAC_TEST_NJOBS``, ``GPAC_TEST_CWT``).

Checks (skipped when their data or reference file is absent):

1. 77-configuration search nested in LOSO, 63 subjects, seed 42 -> pooled AUC 0.8265306122448981
   (quick mode: per-fold thresholds of the first folds)
2. fixed-depth nested pipeline, LOSO, 63 subjects, seed 42 -> AUC 0.8346938775510204
3. apparent 77-cell grid on the seed-42 5 folds -> k=24/depth=3 = 0.9486 (all 77 cells vs the submitted grid CSV
   when ``GPAC_GRID_CSV`` / ``--grid-csv`` points to it)
4. Table I, 63 subjects, median aggregation: every row (Delta-Alpha strength r_rb, Holm p, ...)
5. GPAC extraction of the first 2 windows of sub-003 vs ``gpac_features/sub-003_gpac_features.csv`` (<= 1e-10)

Reference values are stored in ``tests/reference_values.json``; the release code never reads them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import gpac  # noqa: E402,F401  (first: sets single-threaded BLAS/OpenMP before numpy is imported)
from gpac import config  # noqa: E402

import numpy as np  # noqa: E402

REF_FILE = Path(__file__).resolve().parent / "reference_values.json"
AUC_TOL = 1e-12


class Skip(Exception):
    pass


def _skip(msg: str):
    """Skip a check (pytest skip under pytest, :class:`Skip` when run as a script)."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


OPTS = dict(full=os.environ.get("GPAC_TEST_FULL", "") == "1",
            cache=os.environ.get("GPAC_TEST_CACHE") or None,
            grid_csv=os.environ.get("GPAC_GRID_CSV") or None,
            n_jobs=int(os.environ.get("GPAC_TEST_NJOBS", config.N_JOBS)),
            cwt=os.environ.get("GPAC_TEST_CWT", "conv"),
            folds=None)
REPORT: list[dict] = []


def _ref(key: str):
    if not REF_FILE.exists():
        _skip(f"reference file absent: {REF_FILE.relative_to(REPO)}")
    return json.loads(REF_FILE.read_text(encoding="utf-8"))[key]


def _record(name: str, expected, got, passed: bool, tol: str = "") -> bool:
    REPORT.append(dict(name=name, expected=expected, got=got, passed=bool(passed)))
    flag = "PASS" if passed else "FAIL"
    print(f"  [{flag}] {name}: expected {expected!r}  got {got!r}{('  (' + tol + ')') if tol else ''}", flush=True)
    return bool(passed)


def _close(a, b, tol=AUC_TOL) -> bool:
    return abs(float(a) - float(b)) <= tol


def _dev63():
    from gpac import data
    if not config.FEATURE_DIR.exists():
        _skip(f"feature folder absent: {config.FEATURE_DIR}")
    W, X, y = data.load_subjects(drop_nan=False)
    X63, y63 = data.cohort63(X, y)
    return W, X, y, X63, y63


# ------------------------------------------------------------------------------------------------- check 1
def test_nested_search_loso63():
    """77-configuration search nested in LOSO (63 subjects, seed 42)."""
    from sklearn.model_selection import LeaveOneOut
    from joblib import Parallel, delayed
    from gpac import data, models
    ref = _ref("nested_search_loso63")
    ref_thr = ref["thresholds"]
    W, X65, y65, X63, y63 = _dev63()
    X, y = X63.values, y63.values
    splits = list(LeaveOneOut().split(X))
    n = len(splits)
    if OPTS["full"]:
        lo, hi = OPTS["folds"] or (0, n)
    else:
        lo, hi = 0, 3
    cache = Path(OPTS["cache"]) if OPTS["cache"] else None
    todo = [f for f in range(lo, hi) if not (cache and (cache / f"search_fold{f:02d}.json").exists())]
    t0 = time.time()
    out = Parallel(n_jobs=OPTS["n_jobs"])(delayed(models.search_outer_fold)(X, y, *splits[f], 42, False) for f in todo)
    print(f"  check 1: {len(todo)} folds computed in {time.time() - t0:.0f} s", flush=True)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        for f, (te, p, k, d, thr) in zip(todo, out):
            (cache / f"search_fold{f:02d}.json").write_text(json.dumps(dict(te=te.tolist(), p=p.tolist(), k=int(k), d=int(d), thr=float(thr))))
    got = dict(zip(todo, out))
    if cache:
        for fp in sorted(cache.glob("search_fold*.json")):
            f = int(fp.stem[-2:])
            if f not in got:
                r = json.loads(fp.read_text())
                got[f] = (np.array(r["te"]), np.array(r["p"]), r["k"], r["d"], r["thr"])
    ok = True
    dmax = max(abs(got[f][4] - ref_thr[f]) for f in got)
    ok &= _record(f"check1 per-fold Youden thresholds ({len(got)} folds)",
                  "max |diff| <= 1e-12", float(dmax), dmax <= AUC_TOL)
    if len(got) < n:
        print(f"  check 1: {len(got)}/{n} folds available -> pooled AUC not evaluated (use --full)", flush=True)
        assert ok
        return
    r = models.collect_search(n, [got[f] for f in range(n)])
    s = models.summarize_search(y, r)
    P = ref["P63_faithful_LOSO63"]
    ok &= _record("check1 P63 pooled AUC", P["pooled_auc"], s["pooled_auc"], _close(s["pooled_auc"], P["pooled_auc"]))
    ok &= _record("check1 P63 bootstrap CI", P["ci"], list(s["ci"]), np.allclose(s["ci"], P["ci"], atol=AUC_TOL, rtol=0))
    ok &= _record("check1 P63 chosen (k, depth) counts", P["chosen_k_depth"], s["chosen_k_depth"], s["chosen_k_depth"] == P["chosen_k_depth"])
    ok &= _record("check1 P63 median threshold", P["thr_median"], s["thr_median"], _close(s["thr_median"], P["thr_median"]))
    nt = {k: s["nested_thr"][k] for k in ("acc", "sens", "spec")}
    ok &= _record("check1 P63 nested-threshold acc/sens/spec", {k: P["nested_thr"][k] for k in nt}, nt,
                  all(_close(nt[k], P["nested_thr"][k]) for k in nt))
    # hold-out sanity check: search on all 63, predict sub-014 / sub-038
    model, idx, k, d, thr = models.fit_search_final(X, y, 42)
    _, _, Xho, yho = data.split_holdout(X65, y65)
    p = model.predict_proba(Xho.values[:, idx])[:, 1]
    H = ref["holdout_check"]
    got_h = dict(k=int(k), depth=int(d), threshold=float(thr), p_ad={s_: float(v) for s_, v in zip(Xho.index, p)})
    exp_h = dict(k=H["k"], depth=H["depth"], threshold=H["threshold"], p_ad={s_: v["p_ad"] for s_, v in H["subjects"].items()})
    ok &= _record("check1 hold-out check (k, depth, threshold, P(AD))", exp_h, got_h,
                  got_h["k"] == exp_h["k"] and got_h["depth"] == exp_h["depth"] and _close(thr, H["threshold"])
                  and all(_close(got_h["p_ad"][s_], exp_h["p_ad"][s_]) for s_ in exp_h["p_ad"]))
    assert ok


# ------------------------------------------------------------------------------------------------- check 2
def test_fixed_depth_loso63():
    """Fixed-depth (3) nested pipeline, k from K_GRID, LOSO, 63 subjects, seed 42."""
    from gpac import metrics, models
    ref = _ref("fixed_depth_loso63")
    _, _, _, X63, y63 = _dev63()
    t0 = time.time()
    r = models.nested_cv(X63.values, y63.values, list(X63.columns), seed=42, n_jobs=OPTS["n_jobs"])
    print(f"  check 2: nested_cv in {time.time() - t0:.0f} s", flush=True)
    y = y63.values
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, r.oof))
    ok = _record("check2 fixed-depth AUC", ref["auc"], auc, _close(auc, ref["auc"]))
    ci = metrics.bootstrap_auc_ci(y, r.oof)
    ok &= _record("check2 bootstrap CI", ref["ci"], list(ci), np.allclose(ci, ref["ci"], atol=AUC_TOL, rtol=0))
    ks, cnt = np.unique(r.chosen_k, return_counts=True)
    kc = {str(int(a)): int(b) for a, b in zip(ks, cnt)}
    ok &= _record("check2 chosen-k counts", ref["k_counts"], kc, kc == ref["k_counts"])
    ok &= _record("check2 k median / threshold median", [ref["k_median"], ref["thr_median"]],
                  [float(np.median(r.chosen_k)), float(np.median(r.thresholds))],
                  _close(np.median(r.chosen_k), ref["k_median"]) and _close(np.median(r.thresholds), ref["thr_median"]))
    nt = metrics.nested_threshold_metrics(y, r.oof, r.subject_thresholds())
    ok &= _record("check2 nested-threshold metrics", {k: ref["nested_thr"][k] for k in ("acc", "sens", "spec")},
                  {k: nt[k] for k in ("acc", "sens", "spec")}, all(_close(nt[k], ref["nested_thr"][k]) for k in ("acc", "sens", "spec")))
    oof = dict(zip(X63.index, r.oof.round(6).tolist()))
    ok &= _record("check2 per-subject OOF (rounded 1e-6)", "all 63 equal", sum(oof[s] == v for s, v in ref["oof"].items()),
                  oof == ref["oof"])
    assert ok


# ------------------------------------------------------------------------------------------------- check 3
def test_apparent_grid():
    """Apparent (leaky) 77-cell grid on the seed-42 5 folds; k=24/depth=3 -> 0.9486."""
    import pandas as pd
    from gpac import models
    ref = _ref("apparent_grid")
    _, _, _, X63, y63 = _dev63()
    g = models.apparent_grid(X63.values, y63.values, seed=42)
    s = models.summarize_grid(g)
    ok = _record("check3 apparent k=24/d=3 vs 0.9486", 0.9486, round(g[(24, 3)], 4), abs(g[(24, 3)] - 0.9486) < 5e-5)
    ok &= _record("check3 apparent k=24/d=3 full precision", ref["k24_d3"], g[(24, 3)],
                  _close(g[(24, 3)], ref["k24_d3"]))
    ok &= _record("check3 grid max / median / argmax", [ref["max"], ref["median"], ref["argmax"]], [s["max"], s["median"], s["argmax"]],
                  _close(s["max"], ref["max"]) and _close(s["median"], ref["median"]) and s["argmax"] == ref["argmax"])
    csv = OPTS["grid_csv"]
    if csv and Path(csv).exists():
        t = pd.read_csv(csv)
        diffs = [abs(g[(int(r.k_features), int(r.max_depth))] - r.mean_auc) for r in t.itertuples()]
        ok &= _record(f"check3 all {len(diffs)} cells vs submitted grid CSV", "77 cells, max |diff| <= 1e-9",
                      f"{len(diffs)} cells, max |diff| = {max(diffs):.2e}", len(diffs) == 77 and max(diffs) <= 1e-9)
    else:
        print("  check 3: grid CSV not given (GPAC_GRID_CSV / --grid-csv) -> 77-cell CSV comparison skipped", flush=True)
    assert ok


# ------------------------------------------------------------------------------------------------- check 4
def test_group_table_median63():
    """Table I on the 63 subjects (subject medians): Delta-Alpha strength r_rb and Holm p, and every other cell."""
    from gpac import data, stats
    ref = _ref("group_table_median63")
    W, _, _, _, _ = _dev63()
    X, y = data.aggregate(data.windows63(W), "median")
    t = stats.effect_table(X, y).to_dict(orient="records")
    da = next(r for r in t if r["pair"] == "Delta_Alpha" and r["summary"] == "strength")
    da_ref = next(r for r in ref if r["pair"] == "Delta_Alpha" and r["summary"] == "strength")
    ok = _record("check4 Delta_Alpha strength rank-biserial", da_ref["r_rb"], da["r_rb"], _close(da["r_rb"], da_ref["r_rb"]))
    ok &= _record("check4 Delta_Alpha strength Holm p", da_ref["p_holm"], da["p_holm"], _close(da["p_holm"], da_ref["p_holm"], 1e-15))
    ok &= _record("check4 Delta_Alpha strength r_rb CI", [da_ref["r_rb_lo"], da_ref["r_rb_hi"]], [da["r_rb_lo"], da["r_rb_hi"]],
                  _close(da["r_rb_lo"], da_ref["r_rb_lo"]) and _close(da["r_rb_hi"], da_ref["r_rb_hi"]))
    num = [k for k in ref[0] if isinstance(ref[0][k], float)]
    dmax = max(abs(a[k] - b[k]) / max(abs(b[k]), 1e-300) for a, b in zip(t, ref) for k in num)
    same_keys = [(a["pair"], a["summary"]) for a in t] == [(b["pair"], b["summary"]) for b in ref]
    ok &= _record("check4 all 18 rows x numeric fields (max relative diff)", "<= 1e-12", float(dmax), same_keys and dmax <= 1e-12)
    assert ok


# ------------------------------------------------------------------------------------------------- check 5
def test_gpac_extraction_sub003():
    """Submitted GPAC extraction of the first 2 windows of sub-003 vs the stored CSV."""
    import pandas as pd
    from gpac import features
    fif = config.FIF_DIR / "sub-003_preprocessed_raw.fif"
    csv = config.FEATURE_DIR / "sub-003_gpac_features.csv"
    if not fif.exists() or not csv.exists():
        _skip("sub-003 .fif or stored CSV absent")
    ref = pd.read_csv(csv)
    t0 = time.time()
    new = features.extract_subject(fif, label=int(ref["Label"].iloc[0]), max_windows=2, cwt_method=OPTS["cwt"])
    print(f"  check 5: 2 windows in {time.time() - t0:.0f} s (cwt_method={OPTS['cwt']})", flush=True)
    feat = features.feature_columns()
    a, b = ref[feat].to_numpy()[:2], new[feat].to_numpy()
    dabs = float(np.abs(a - b).max())
    drel = float((np.abs(a - b) / np.maximum(np.abs(a), 1e-300)).max())
    ok = _record(f"check5 sub-003 windows 0-1, {len(feat)} features, max |diff|", "<= 1e-10", dabs, dabs <= 1e-10 and b.shape == a.shape)
    print(f"  check 5: max relative diff {drel:.3e}", flush=True)
    meta = ["Subject", "Label", "FS_Hz", "WinIdx", "StartSec", "EndSec"]
    ok &= _record("check5 meta columns and column order", "identical", list(new.columns) == list(ref.columns)
                  and new[meta].equals(ref[meta].iloc[:2]), list(new.columns) == list(ref.columns) and new[meta].equals(ref[meta].iloc[:2]))
    assert ok


CHECKS = {1: test_nested_search_loso63, 2: test_fixed_depth_loso63, 3: test_apparent_grid,
          4: test_group_table_median63, 5: test_gpac_extraction_sub003}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="check 1 on all LOSO folds (or --folds)")
    ap.add_argument("--only", default="1,2,3,4,5", help="comma-separated check numbers")
    ap.add_argument("--folds", default=None, help="check 1 fold range a:b (with --full; combine chunks via --cache)")
    ap.add_argument("--cache", default=OPTS["cache"], help="folder for per-fold results of check 1")
    ap.add_argument("--grid-csv", default=OPTS["grid_csv"], help="submitted 77-cell grid CSV for check 3")
    ap.add_argument("--n-jobs", type=int, default=OPTS["n_jobs"])
    ap.add_argument("--cwt", default=OPTS["cwt"], choices=["conv", "fft"], help="CWT method for check 5")
    ap.add_argument("--json", default=None, help="write the check report to this JSON file")
    a = ap.parse_args(argv)
    OPTS.update(full=a.full, cache=a.cache, grid_csv=a.grid_csv, n_jobs=a.n_jobs, cwt=a.cwt,
                folds=tuple(int(v) for v in a.folds.split(":")) if a.folds else None)
    failed = 0
    for i in [int(v) for v in a.only.split(",")]:
        fn = CHECKS[i]
        print(f"check {i}: {fn.__doc__.strip().splitlines()[0]}", flush=True)
        try:
            fn()
        except Skip as e:
            print(f"  [SKIP] {e}", flush=True)
        except AssertionError:
            failed += 1
    if a.json:
        Path(a.json).write_text(json.dumps(REPORT, indent=1, default=str))
    print(f"\n{sum(r['passed'] for r in REPORT)}/{len(REPORT)} comparisons passed; {failed} check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
