"""Fixed-depth nested pipeline (depth-3 RF, k from 4..648 chosen by inner CV), LOSO on the 63 development subjects.

Two feature sets:

* ``submitted``: the submitted GPAC features (``gpac_features/``), subject medians of all 648 features;
* ``r3mi``: the matched-bandwidth MI features (``<GPAC_MB_DIR>/mi``), feature blocks with any NaN dropped
  (558 features), subject medians.

For each feature set the reference run is seed 42 (pooled AUC, stratified-bootstrap 95% CI, nested-threshold
metrics, chosen-k distribution, median threshold, out-of-fold P(AD)); full mode adds seeds 0-9 (each seed sets the
inner-split seed and the ranker/classifier ``random_state``), summarised as mean, SD (ddof 1), min and max.

Usage::

    python scripts/run_fixed_depth.py --quick                      # seed 42 only, both feature sets
    python scripts/run_fixed_depth.py                              # seed 42 + seeds 0-9 (about 25 min per feature
                                                                   # set with 4 workers)
    python scripts/run_fixed_depth.py --features submitted --seeds 0-4 --cache-dir results/cache/fixed_depth
                                                                   # run part of the sweep; finished runs are cached
                                                                   # and reused by later calls

Output: ``results/run_fixed_depth.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP)
from gpac import config, data, metrics, models  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

FEATURE_SETS = ("submitted", "r3mi")
SWEEP_SEEDS = list(range(10))


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = dict(python=sys.version.split()[0])
    for pkg in ("numpy", "scikit-learn", "pywavelets", "mne"):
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
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            vals = range(int(a), int(b) + 1)
        else:
            vals = [int(part)]
        out += [v for v in vals if v not in out]
    return out


def load_cohort(fs: str, feature_dir: Path):
    """63-subject matrix for one feature set: submitted = all features; r3mi = NaN blocks dropped (as the originals)."""
    _, X, y = data.load_subjects(feature_dir, how="median", drop_nan=(fs == "r3mi"))
    return data.cohort63(X, y)


def fingerprint(X, y) -> str:
    h = hashlib.sha1(np.ascontiguousarray(X.values).tobytes())
    h.update(np.ascontiguousarray(y.values).tobytes()); h.update("|".join(X.columns).encode())
    return h.hexdigest()


def run_seed(X, y, seed: int, n_jobs: int, cache: Path | None, fs: str, fp: str) -> dict:
    """One nested LOSO run (cached by feature set, seed and data fingerprint)."""
    path = cache / f"{fs}_seed{seed}.json" if cache else None
    if path and path.exists():
        d = json.loads(path.read_text())
        if d.get("fingerprint") == fp:
            return d
    t0 = time.time()
    r = models.nested_cv(X.values, y.values, list(X.columns), seed=seed, depth=3, n_jobs=n_jobs)
    d = dict(fingerprint=fp, seed=seed, oof=r.oof.tolist(), chosen_k=[int(k) for k in r.chosen_k],
             thresholds=[float(t) for t in r.thresholds], fold_of=r.fold_of.tolist(), minutes=(time.time() - t0) / 60)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d))
    return d


def primary_summary(X, y, run: dict) -> dict:
    """Seed-42 summary, with the same keys as the original ``primary`` block."""
    yv = y.values
    oof = np.asarray(run["oof"])
    thr_subject = np.asarray([run["thresholds"][f] for f in run["fold_of"]])
    ks, cnt = np.unique(run["chosen_k"], return_counts=True)
    return dict(cohort=63, seed=run["seed"], n=int(len(yv)), n_ad=int(yv.sum()), n_features=int(X.shape[1]),
                auc=float(roc_auc_score(yv, oof)), ci=list(metrics.bootstrap_auc_ci(yv, oof)),
                nested_thr=metrics.nested_threshold_metrics(yv, oof, thr_subject),
                k_counts={str(int(a)): int(b) for a, b in zip(ks, cnt)},
                k_median=float(np.median(run["chosen_k"])), thr_median=float(np.median(run["thresholds"])),
                oof=dict(zip(X.index, oof.round(6).tolist())))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", choices=FEATURE_SETS + ("both",), default="both")
    ap.add_argument("--feature-dir", type=Path, default=None,
                    help="submitted GPAC features (default: GPAC_FEATURE_DIR or gpac_features/)")
    ap.add_argument("--mb-feature-dir", type=Path, default=None,
                    help="matched-bandwidth R3-MI features (default: <GPAC_MB_DIR>/mi)")
    ap.add_argument("--quick", action="store_true", help="seed 42 only")
    ap.add_argument("--seeds", default=None, help="sweep seeds, e.g. 0-9 (default 0-9; ignored with --quick)")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS, help="workers over outer folds (default 4)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="store / reuse finished runs (to split the sweep)")
    ap.add_argument("--out", type=Path, default=None, help="default: <GPAC_RESULTS_DIR>/run_fixed_depth.json")
    a = ap.parse_args(argv)

    dirs = dict(submitted=a.feature_dir or config.FEATURE_DIR, r3mi=a.mb_feature_dir or (config.MB_DIR / "mi"))
    sets = FEATURE_SETS if a.features == "both" else (a.features,)
    sweep = [] if a.quick else (parse_seeds(a.seeds) if a.seeds else SWEEP_SEEDS)
    out = dict(script="run_fixed_depth", mode="quick" if a.quick else "full", versions=versions(),
               protocol=dict(classifier="RF, 100 trees, max_depth 3, class_weight balanced",
                             ranker="same RF, MDI importance, stable argsort", k_grid=config.K_GRID,
                             inner="StratifiedKFold(5, shuffle=True, random_state=seed)", outer="LeaveOneOut",
                             threshold="Youden on inner out-of-fold predictions of the chosen k",
                             excluded=list(config.HOLD_OUT)),
               results={})
    for fs in sets:
        X, y = load_cohort(fs, dirs[fs])
        fp = fingerprint(X, y)
        print(f"[{fs}] X {X.shape}, {int(y.sum())} AD", flush=True)
        r42 = run_seed(X, y, config.SEED, a.n_jobs, a.cache_dir, fs, fp)
        res = dict(primary=primary_summary(X, y, r42))
        p = res["primary"]
        print(f"[{fs}] seed 42: AUC {p['auc']!r} CI {p['ci']} k_median {p['k_median']} ({r42['minutes']:.1f} min)",
              flush=True)
        if sweep:
            seeds = {}
            for s in sweep:
                r = run_seed(X, y, s, a.n_jobs, a.cache_dir, fs, fp)
                seeds[str(s)] = float(roc_auc_score(y.values, r["oof"]))
                print(f"[{fs}] seed {s}: AUC {seeds[str(s)]!r}", flush=True)
            v = np.array(list(seeds.values()))
            res["seeds"] = seeds
            res["seeds_summary"] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                        min=float(v.min()), max=float(v.max()))
        out["results"][fs] = res

    path = a.out or (config.RESULTS_DIR / "run_fixed_depth.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
