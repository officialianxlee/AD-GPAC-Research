"""Classifier comparison and RF depth sweep under nested LOSO, 63 development subjects, submitted GPAC features.

Arms (every one uses nested LOSO; the feature ranking, k and the threshold are chosen inside each outer training set):

* ``RF``, ``SVM``, ``LR``, ``KNN``, ``XGBt``: joint (k, hyper-parameter) inner search
  (:func:`gpac.models.classifier_outer_fold`); the ranker is a depth-3 RF, or untuned XGBoost (gain) for tuned
  XGBoost (``XGBt``). ``XGBt`` is run at seed 42 only, as in the original protocol.
* ``DT``: a depth-3 decision tree used as its own ranker (:func:`gpac.models.model_nested_loso`).
* ``XGB`` (optional, not run by default): untuned XGBoost as its own ranker. It is no longer reported.
* RF depth sweep: the fixed-depth nested pipeline (:func:`gpac.models.nested_cv`) with ranker depth = classifier depth
  in {2, 3, 5, unlimited}.

Seed 42 is the reference run: pooled AUC, stratified-bootstrap 95% CI, nested-threshold metrics and the paired
bootstrap AUC difference against RF. Full mode adds seeds 0-9 (mean, SD ddof 1; depth: mean and SD of the paired
per-seed differences against depth 3).

Built-in consistency check: the RF arm (classifier code) and depth 3 (fixed-depth code) are the same model and
must give the same AUC for every seed that both ran, to 1e-12.

Usage::

    python scripts/run_classifiers.py --quick              # seed 42 only (~25 min with 4 workers)
    python scripts/run_classifiers.py                      # seed 42 + seeds 0-9 (several hours with 4 workers)
    python scripts/run_classifiers.py --quick --models SVM,LR --depths skip --cache-dir results/cache/classifiers
                                                           # run part of the work; finished (arm, seed) runs are
                                                           # cached, and a later call with all arms reuses them

Output: ``results/run_classifiers.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP; XGBoost and SVC results depend on it)
from gpac import config, data, metrics, models  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

CLF_ARMS = ("RF", "SVM", "LR", "KNN", "XGBt")      # classifier_outer_fold
SELF_RANKED = ("DT", "XGB")                       # model_nested_loso
DEFAULT_MODELS = ("RF", "SVM", "LR", "KNN", "XGBt", "DT")
SEED42_ONLY = ("XGBt",)
DEFAULT_DEPTHS = (2, 3, 5, None)
SWEEP_SEEDS = list(range(10))


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = dict(python=sys.version.split()[0])
    for pkg in ("numpy", "scikit-learn", "pywavelets", "mne", "xgboost"):
        try:
            out[{"scikit-learn": "sklearn", "pywavelets": "pywt"}.get(pkg, pkg)] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def parse_seeds(text: str) -> list[int]:
    """``"0-9"``, ``"42,0-4"`` -> list of ints (order kept, duplicates removed)."""
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if part:
            a, _, b = part.partition("-")
            out += [v for v in range(int(a), int(b or a) + 1) if v not in out]
    return out


def parse_depths(text: str) -> list[int | None]:
    if text.strip().lower() in ("", "skip"):
        return []
    return [None if t.strip().lower() in ("none", "unlimited") else int(t) for t in text.split(",") if t.strip()]


def fingerprint(X: np.ndarray, y: np.ndarray, cols: list[str]) -> str:
    h = hashlib.sha1(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes()); h.update("|".join(cols).encode())
    return h.hexdigest()


class Runner:
    """Runs one (arm, seed) at a time, parallel over the 63 LOSO folds, with an optional on-disk cache."""

    def __init__(self, n_jobs: int, cache: Path | None):
        self.n_jobs, self.cache = n_jobs, cache

    def _cached(self, key: str, fp: str, fn) -> dict:
        path = self.cache / f"{key}.json" if self.cache else None
        if path and path.exists():
            d = json.loads(path.read_text())
            if d.get("fingerprint") == fp:
                return d
        t0 = time.time()
        d = fn()
        d.update(fingerprint=fp, minutes=(time.time() - t0) / 60)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(d))
        print(f"  {key}: AUC {d['auc']!r} ({d['minutes']:.1f} min)", flush=True)
        return d

    def classifier(self, X, y, cols, name, seed, fp) -> dict:
        def fn():
            out = Parallel(n_jobs=self.n_jobs, batch_size=1)(
                delayed(models.classifier_outer_fold)(X, y, cols, name, seed, te) for te in range(len(y)))
            oof = [None] * len(y); thr = [None] * len(y); ks = [None] * len(y); hs = [None] * len(y)
            for te, p, k, h, t in out:
                oof[te], thr[te], ks[te], hs[te] = p, t, int(k), int(h)
            return dict(oof=oof, thresholds=thr, chosen_k=ks, hp_index=hs, auc=float(roc_auc_score(y, oof)))
        return self._cached(f"{name}_seed{seed}", fp, fn)

    def self_ranked(self, X, y, cols, name, seed, fp) -> dict:
        def fn():
            out = Parallel(n_jobs=self.n_jobs, batch_size=1)(
                delayed(models.model_nested_loso)(X, y, cols, name, seed, folds=[te]) for te in range(len(y)))
            oof = [float(r["oof"][te]) for te, r in enumerate(out)]
            return dict(oof=oof, thresholds=[r["thresholds"][0] for r in out],
                        chosen_k=[int(r["chosen_k"][0]) for r in out], auc=float(roc_auc_score(y, oof)))
        return self._cached(f"{name}_seed{seed}", fp, fn)

    def depth(self, X, y, cols, depth, seed, fp) -> dict:
        def fn():
            r = models.nested_cv(X, y, cols, seed=seed, depth=depth, n_jobs=self.n_jobs)
            return dict(oof=r.oof.tolist(), thresholds=r.subject_thresholds().tolist(),
                        chosen_k=[int(k) for k in r.chosen_k], auc=float(roc_auc_score(y, r.oof)))
        return self._cached(f"depth{depth}_seed{seed}", fp, fn)


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--feature-dir", type=Path, default=None,
                    help="submitted GPAC features (default: GPAC_FEATURE_DIR or gpac_features/)")
    ap.add_argument("--quick", action="store_true", help="seed 42 only")
    ap.add_argument("--seeds", default=None, help="sweep seeds, e.g. 0-9 (default 0-9; ignored with --quick)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help=f"comma list from {CLF_ARMS + SELF_RANKED} (default: {','.join(DEFAULT_MODELS)}; "
                         "'none' to skip)")
    ap.add_argument("--depths", default="2,3,5,none",
                    help="RF depth sweep, comma list ('none' = unlimited depth); 'skip' to skip the sweep")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS, help="workers over LOSO folds (default 4)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="store / reuse finished (arm, seed) runs")
    ap.add_argument("--out", type=Path, default=None, help="default: <GPAC_RESULTS_DIR>/run_classifiers.json")
    a = ap.parse_args(argv)

    names = [] if a.models.strip().lower() in ("none", "skip", "") else [m.strip() for m in a.models.split(",")]
    for m in names:
        if m not in CLF_ARMS + SELF_RANKED:
            ap.error(f"unknown model {m!r}")
    depths = parse_depths(a.depths)
    sweep = [] if a.quick else (parse_seeds(a.seeds) if a.seeds else SWEEP_SEEDS)
    seeds_all = [config.SEED] + [s for s in sweep if s != config.SEED]

    # Classifier arms load as r1_core.load (feature blocks with a NaN dropped); the depth sweep as revision_core
    # (all features). Both give the same 648 features for the submitted GPAC features.
    W = data.load_windows(a.feature_dir)
    Xc, yc = data.cohort63(*data.aggregate(data.drop_nan_blocks(W), "median"))
    Xd, yd = data.cohort63(*data.aggregate(W, "median"))
    assert list(Xc.index) == list(Xd.index)
    y = yc.values
    cols_c, cols_d = list(Xc.columns), list(Xd.columns)
    fp_c, fp_d = fingerprint(Xc.values, y, cols_c), fingerprint(Xd.values, yd.values, cols_d)
    print(f"63-subject cohort: {len(y)} subjects, {int(y.sum())} AD, {len(cols_c)} features", flush=True)

    run = Runner(a.n_jobs, a.cache_dir)
    arms: dict[str, dict[int, dict]] = {}
    for m in names:
        for s in ([config.SEED] if m in SEED42_ONLY else seeds_all):
            if m in CLF_ARMS:
                arms.setdefault(m, {})[s] = run.classifier(Xc.values, y, cols_c, m, s, fp_c)
            else:
                arms.setdefault(m, {})[s] = run.self_ranked(Xc.values, y, cols_c, m, s, fp_c)
    dep: dict[str, dict[int, dict]] = {}
    for d in depths:
        for s in seeds_all:
            dep.setdefault(str(d), {})[s] = run.depth(Xd.values, yd.values, cols_d, d, s, fp_d)

    out = dict(script="run_classifiers", mode="quick" if a.quick else "full", versions=versions(),
               cohort=dict(n=int(len(y)), n_ad=int(y.sum()), n_features=len(cols_c), excluded=list(config.HOLD_OUT)),
               protocol=dict(k_grid=config.K_GRID, hp_grids={m: models.HP_GRIDS[m] for m in CLF_ARMS},
                             inner="StratifiedKFold(5, shuffle=True, random_state=seed)", outer="LeaveOneOut",
                             tie_break="smaller k, then the earlier hyper-parameter (grids most regularised first)",
                             bootstrap="2000 stratified resamples, default_rng(42)",
                             seed42_only=list(SEED42_ONLY)),
               consistency={}, classifiers={}, depth={})

    # Consistency: RF through the classifier code == depth 3 through the fixed-depth code.
    if "RF" in arms and "3" in dep:
        common = sorted(set(arms["RF"]) & set(dep["3"]))
        diffs = {str(s): abs(arms["RF"][s]["auc"] - dep["3"][s]["auc"]) for s in common}
        out["consistency"] = dict(rf_classifier_vs_depth3_max_abs_diff=max(diffs.values()), per_seed=diffs,
                                  passed=all(v <= 1e-12 for v in diffs.values()))
        print(f"consistency RF (classifier code) vs depth 3 (fixed-depth code): "
              f"{'PASS' if out['consistency']['passed'] else 'FAIL'} {diffs}", flush=True)

    rf42 = np.asarray(arms["RF"][config.SEED]["oof"]) if "RF" in arms else None
    for m, runs in arms.items():
        p42 = np.asarray(runs[config.SEED]["oof"])
        sw = [runs[s]["auc"] for s in sweep if s in runs and s != config.SEED]
        if m == "RF":
            delta = [0.0, 0.0, 0.0]
        elif rf42 is not None:
            delta = list(metrics.paired_boot_delta(y, p42, rf42))
        else:
            delta = None
        out["classifiers"][m] = dict(
            auc42=runs[config.SEED]["auc"], ci42=list(metrics.bootstrap_auc_ci(y, p42)),
            nested_thr=metrics.nested_threshold_metrics(y, p42, runs[config.SEED]["thresholds"]),
            delta_vs_rf=delta, k_median42=float(np.median(runs[config.SEED]["chosen_k"])),
            seeds=sw, seeds_mean=float(np.mean(sw)) if sw else None,
            seeds_sd=float(np.std(sw, ddof=1)) if len(sw) > 1 else None)
    base = dep.get("3", {})
    for d, runs in dep.items():
        p42 = np.asarray(runs[config.SEED]["oof"])
        r = dict(auc42=runs[config.SEED]["auc"], ci42=list(metrics.bootstrap_auc_ci(y, p42)),
                 k_median42=float(np.median(runs[config.SEED]["chosen_k"])))
        ss = [s for s in sweep if s in runs and s != config.SEED]
        if ss:
            v = np.array([runs[s]["auc"] for s in ss])
            r.update(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                     min=float(v.min()), max=float(v.max()), per_seed=v.tolist(), seeds=ss)
            if all(s in base for s in ss):
                dv = v - np.array([base[s]["auc"] for s in ss])
                r.update(delta_mean=float(dv.mean()), delta_sd=float(dv.std(ddof=1)) if len(dv) > 1 else None)
        out["depth"][d] = r

    for m, r in out["classifiers"].items():
        dl = "" if r["delta_vs_rf"] is None else \
            f" dRF {r['delta_vs_rf'][0]:+.3f} [{r['delta_vs_rf'][1]:+.3f}, {r['delta_vs_rf'][2]:+.3f}]"
        sm = "" if r["seeds_mean"] is None else f" seeds {r['seeds_mean']:.3f} +/- {r['seeds_sd'] or 0:.3f}"
        print(f"{m:5s} AUC42 {r['auc42']:.3f} CI [{r['ci42'][0]:.3f}, {r['ci42'][1]:.3f}]{dl}{sm}")
    for d, r in out["depth"].items():
        sm = "" if "mean" not in r else f" seeds {r['mean']:.3f} +/- {r['sd'] or 0:.3f}"
        print(f"depth {d:4s} AUC42 {r['auc42']:.3f} CI [{r['ci42'][0]:.3f}, {r['ci42'][1]:.3f}]{sm}")

    path = a.out or (config.RESULTS_DIR / "run_classifiers.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {path}")
    return 0 if out["consistency"].get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
