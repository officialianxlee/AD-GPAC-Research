"""The 77-configuration (k x depth) search: apparent grid, nested versions, hold-out check and seed sweep.

The submitted model was chosen by a grid search over k = 20..30 top-ranked features x random-forest depth 2..8
(77 cells), features ranked by a depth-2 RF (MDI importance). This script evaluates that search five ways, all on the
63 development subjects (sub-014 and sub-038 held out), subject-median GPAC features:

``apparent``  the submitted, leaky protocol: one ranking on all 63 subjects, then the mean AUC over the seed-42
              ``StratifiedKFold(5)`` folds for every cell (best cell k=24 / depth 3 = 0.949 +/- 0.047, ddof 0).
              Also mean/SD accuracy at the default 0.5 rule, and the pooled out-of-fold AUC of the k=24 / d=3 cell.
``s2``        the same search nested inside the same seed-42 5 outer folds (ranking, k, depth and threshold chosen
              inside each outer training set): mean of fold AUCs +/- SD (ddof 0) and pooled AUC.
``p63``       the same search nested in leave-one-subject-out CV (the corrected headline), with bootstrap CI,
              nested-threshold accuracy / sensitivity / specificity, the chosen cells and every fold threshold.
``holdout``   the search run once on all 63 subjects, the final model predicting sub-014 and sub-038 (sanity check).
``s1``        as ``p63`` but with the ranker depth matched to each candidate classifier depth.
``seeds``     ``p63`` repeated for other seeds (RF ``random_state`` of ranker and classifier, and the inner
              ``StratifiedKFold`` shuffle); the bootstrap CI seed stays 42.

Usage::

    python scripts/run_search.py --quick                 # apparent, s2, p63, holdout, s1 at seed 42
    python scripts/run_search.py                         # the same plus seeds 0-9
    python scripts/run_search.py --parts seeds --seeds 0-9
    # long LOSO parts can be split across calls with a fold cache; the part is written once all folds exist:
    python scripts/run_search.py --parts p63 --cache cache/run_search --folds 0:32
    python scripts/run_search.py --parts p63 --cache cache/run_search --folds 32:63

Output: ``results/run_search.json``. Parts computed in a call replace the same parts in an existing file; other parts
are kept. Runtime with 4 workers: apparent ~1 min, s2 ~2 min, p63 / s1 / each seed ~9-10 min, holdout ~1 min.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP before numpy is imported)
from gpac import config, data, models  # noqa: E402
from gpac.metrics import bootstrap_auc_ci  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut, StratifiedKFold  # noqa: E402

QUICK_PARTS = ("apparent", "s2", "p63", "holdout", "s1")
ALL_PARTS = QUICK_PARTS + ("seeds",)
SEARCH = dict(k_grid=config.SEARCH_K_GRID, depth_grid=config.SEARCH_D_GRID, ranker="RF MDI, depth 2",
              rf="100 trees, class_weight balanced", inner_cv="StratifiedKFold(5, shuffle=True, random_state=seed)",
              selection="max pooled inner OOF AUC; ties (1e-12) -> smaller k, then smaller depth",
              threshold="Youden J on the inner OOF predictions of the chosen cell")


# ------------------------------------------------------------------------------------------------ helpers
def versions() -> dict:
    out = dict(python=platform.python_version())
    for mod, dist in (("numpy", "numpy"), ("sklearn", "scikit-learn"), ("pywt", "PyWavelets"), ("mne", "mne"),
                      ("pandas", "pandas"), ("joblib", "joblib")):
        try:
            out[mod] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[mod] = None
    return out


def parse_seeds(text: str) -> list[int]:
    """``"0-9"``, ``"0,3,7"`` or a mix (``"0-4,42"``)."""
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def parse_folds(text: str | None):
    if not text:
        return None
    a, b = text.split(":")
    return int(a), int(b)


def apparent_grid_detail(X: np.ndarray, y: np.ndarray, seed: int = config.SEED) -> dict:
    """:func:`gpac.models.apparent_grid` with the per-fold detail kept (same ranking, folds and fits).

    For every cell: fold AUCs, mean and SD (ddof 0) of the fold AUCs, fold accuracies of ``predict`` (the 0.5 rule)
    and their mean and SD, and the pooled out-of-fold AUC.
    """
    order = models.rank_order(X, y, config.SEARCH_RANKER_DEPTH, seed)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    cells = []
    for k in config.SEARCH_K_GRID:
        idx = order[:k]
        for d in config.SEARCH_D_GRID:
            fa, facc, oof, fold_of = [], [], np.zeros(len(y)), np.zeros(len(y), int)
            for f, (tr, te) in enumerate(folds):
                m = models.make_rf(d, seed).fit(X[tr][:, idx], y[tr])
                p = m.predict_proba(X[te][:, idx])[:, 1]
                fa.append(roc_auc_score(y[te], p))
                facc.append(accuracy_score(y[te], m.predict(X[te][:, idx])))
                oof[te] = p; fold_of[te] = f
            cells.append(dict(k=k, depth=d, mean_auc=float(np.mean(fa)), sd_auc=float(np.std(fa)),
                              mean_acc=float(np.mean(facc)), sd_acc=float(np.std(facc)),
                              pooled_auc=float(roc_auc_score(y, oof)), fold_auc=[float(a) for a in fa],
                              _oof=oof, _fold=fold_of, _idx=idx))
    return dict(order=order, folds=folds, cells=cells)


def fingerprint(X: np.ndarray, y: np.ndarray, splits) -> str:
    h = hashlib.sha256(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    for _, te in splits:
        h.update(np.asarray(te).tobytes())
    return h.hexdigest()[:16]


def run_outer_folds(X, y, splits, seed: int, matched: bool, n_jobs: int, cache: Path | None, key: str,
                    fold_range=None):
    """Outer folds of the nested search (``models.search_outer_fold``), optionally cached one JSON per fold.

    Returns the fold outputs in fold order once every fold is available, else ``None``.
    """
    n = len(splits)
    lo, hi = fold_range if fold_range else (0, n)
    hi = min(hi, n)
    got = {}
    cdir = None
    if cache is not None:
        cdir = cache / key
        cdir.mkdir(parents=True, exist_ok=True)
        fp = fingerprint(X, y, splits)
        meta = cdir / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["fingerprint"] != fp:
            raise SystemExit(f"cache {cdir} was made from different data or splits; use another --cache folder")
        meta.write_text(json.dumps(dict(fingerprint=fp, seed=seed, matched=matched, n_folds=n)))
        for f in range(n):
            pf = cdir / f"fold_{f:03d}.json"
            if pf.exists():
                r = json.loads(pf.read_text())
                got[f] = (np.array(r["te"]), np.array(r["p"]), r["k"], r["d"], r["thr"])
    todo = [f for f in range(lo, hi) if f not in got]
    if todo:
        t0 = time.time()
        out = Parallel(n_jobs=n_jobs)(delayed(models.search_outer_fold)(X, y, *splits[f], seed, matched)
                                      for f in todo)
        for f, (te, p, k, d, thr) in zip(todo, out):
            got[f] = (te, p, int(k), int(d), float(thr))
            if cdir is not None:
                (cdir / f"fold_{f:03d}.json").write_text(json.dumps(
                    dict(te=np.asarray(te).tolist(), p=np.asarray(p).tolist(), k=int(k), d=int(d), thr=float(thr))))
        print(f"  {key}: {len(todo)} folds in {time.time() - t0:.0f} s", flush=True)
    missing = [f for f in range(n) if f not in got]
    if missing:
        print(f"  {key}: {n - len(missing)}/{n} folds done; part not written yet", flush=True)
        return None
    return [got[f] for f in range(n)]


def search_block(y, subjects, r: models.SearchResult, seed: int, outer: str, matched: bool) -> dict:
    s = models.summarize_search(y, r)
    thr = np.array([t for *_, t in r.chosen])
    s.update(seed=seed, n=len(y), n_ad=int(y.sum()), outer_cv=outer,
             ranker="matched to classifier depth" if matched else "depth 2",
             fold_thresholds=dict(values=thr.tolist(), mean=float(thr.mean()), sd_ddof1=float(thr.std(ddof=1)),
                                  min=float(thr.min()), max=float(thr.max()),
                                  q25=float(np.percentile(thr, 25)), q75=float(np.percentile(thr, 75))),
             oof=dict(subject=list(subjects), y=y.astype(int).tolist(), p_ad=r.oof.tolist(),
                      fold=r.fold_of.astype(int).tolist(), threshold=r.thr_of.tolist(),
                      chosen_k_depth_thr_per_fold=[[int(k), int(d), float(t)] for k, d, t in r.chosen]))
    return s


def loso_search(X, y, subjects, seed, matched, args, key):
    splits = list(LeaveOneOut().split(X))
    out = run_outer_folds(X, y, splits, seed, matched, args.n_jobs, args.cache, key, args.folds)
    if out is None:
        return None
    return search_block(y, subjects, models.collect_search(len(y), out), seed, "LOSO", matched)


# ------------------------------------------------------------------------------------------------ parts
def part_apparent(X, y, subjects, cols, args) -> dict:
    g = apparent_grid_detail(X, y, config.SEED)
    cells = g["cells"]
    means = np.array([c["mean_auc"] for c in cells])
    best = cells[int(np.argmax(means))]  # first maximum in (k, depth) order
    c24 = next(c for c in cells if c["k"] == 24 and c["depth"] == 3)
    return dict(
        seed=config.SEED, n=len(y), n_ad=int(y.sum()),
        protocol="depth-2 MDI ranking on all 63 subjects; mean of the 5 fold AUCs of StratifiedKFold(5, shuffle=True, "
                 "random_state=42); SD ddof 0 (leaky: ranking, k and depth all see the test folds)",
        summary=dict(max=best["mean_auc"], argmax=dict(k=best["k"], depth=best["depth"]),
                     k24_d3=c24["mean_auc"], k24_d3_sd=c24["sd_auc"],
                     median=float(np.median(means)), min=float(means.min())),
        cells=[{k: v for k, v in c.items() if not k.startswith("_")} for c in cells],
        k24_d3_cell=dict(fold_auc=c24["fold_auc"], mean_fold_auc=c24["mean_auc"], sd_fold_auc=c24["sd_auc"],
                         mean_acc=c24["mean_acc"], sd_acc=c24["sd_acc"], pooled_auc=c24["pooled_auc"],
                         features=[cols[i] for i in c24["_idx"]], features_idx=[int(i) for i in c24["_idx"]],
                         oof=dict(subject=list(subjects), y=y.astype(int).tolist(), p_ad=c24["_oof"].tolist(),
                                  fold=c24["_fold"].tolist())),
    )


def part_s2(X, y, subjects, args):
    seed = config.SEED
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    out = run_outer_folds(X, y, splits, seed, False, args.n_jobs, args.cache, f"kfold5_seed{seed}_faithful", None)
    return search_block(y, subjects, models.collect_search(len(y), out), seed,
                        "StratifiedKFold(5, shuffle=True, random_state=42) (the apparent-grid folds)", False)


def part_holdout(X, y, X_hold, y_hold) -> dict:
    model, idx, k, d, thr = models.fit_search_final(X, y, config.SEED)
    p = model.predict_proba(X_hold.values[:, idx])[:, 1]
    return dict(seed=config.SEED, k=int(k), depth=int(d), threshold=float(thr),
                protocol="inner search on all 63 development subjects; final model predicts the two hold-outs once",
                subjects={s: dict(label=int(lab), p_ad=float(pp), pred=int(pp >= thr))
                          for s, lab, pp in zip(X_hold.index, y_hold.values, p)})


def seed_summary(seeds_block: dict, auc42: float | None) -> dict:
    rs = [seeds_block[s] for s in sorted(seeds_block, key=int)]
    a = np.array([r["pooled_auc"] for r in rs])
    out = dict(seeds=[r["seed"] for r in rs], mean=float(a.mean()),
               sd_ddof1=float(a.std(ddof=1)) if len(a) > 1 else None, min=float(a.min()), max=float(a.max()),
               mean_sens=float(np.mean([r["nested_thr"]["sens"] for r in rs])),
               mean_spec=float(np.mean([r["nested_thr"]["spec"] for r in rs])),
               mean_acc=float(np.mean([r["nested_thr"]["acc"] for r in rs])))
    if auc42 is not None:
        out["seed42_rank"] = int((a > auc42).sum()) + 1  # rank of the seed-42 AUC among these seeds plus seed 42
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="seed-42 parts only: " + ", ".join(QUICK_PARTS))
    ap.add_argument("--parts", help="comma-separated subset of " + ", ".join(ALL_PARTS))
    ap.add_argument("--seeds", default="0-9", help="seeds of the 'seeds' part (default 0-9)")
    ap.add_argument("--n-jobs", type=int, default=config.N_JOBS, help="parallel outer folds (default 4)")
    ap.add_argument("--cache", type=Path, help="folder for per-fold outputs (lets long parts be split across calls)")
    ap.add_argument("--folds", help="START:STOP, compute only these outer folds of the LOSO parts (needs --cache)")
    ap.add_argument("--feature-dir", type=Path, default=None, help="GPAC feature CSVs (default: gpac.config)")
    ap.add_argument("--out", type=Path, default=config.RESULTS_DIR / "run_search.json")
    args = ap.parse_args(argv)
    args.folds = parse_folds(args.folds)
    if args.folds and args.cache is None:
        ap.error("--folds needs --cache")
    parts = [p.strip() for p in args.parts.split(",")] if args.parts else list(QUICK_PARTS if args.quick else ALL_PARTS)
    bad = [p for p in parts if p not in ALL_PARTS]
    if bad:
        ap.error(f"unknown part(s) {bad}; choose from {ALL_PARTS}")

    W = data.load_windows(args.feature_dir)
    X65, y65 = data.aggregate(W, "median")
    X63, y63, X_hold, y_hold = data.split_holdout(X65, y65)
    assert len(y63) == 63 and int(y63.sum()) == 35, (len(y63), int(y63.sum()))
    X, y, subjects, cols = X63.values, y63.values, list(X63.index), list(X63.columns)
    print(f"X63 {X.shape}, {int(y.sum())} AD / {int((y == 0).sum())} HC; parts {parts}", flush=True)

    res = json.loads(args.out.read_text()) if args.out.exists() else {}
    res["versions"] = versions()
    res["search"] = SEARCH

    def save(name, block, t0):
        if block is None:
            return
        block["runtime_s"] = round(time.time() - t0, 1)
        res[name] = block
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, default=float))
        print(f"  wrote {name} ({block['runtime_s']} s)", flush=True)

    for part in parts:
        t0 = time.time()
        print(f"[{part}]", flush=True)
        if part == "apparent":
            b = part_apparent(X, y, subjects, cols, args)
            save("apparent_grid", b, t0)
            s = b["summary"]
            print(f"  max {s['max']:.4f} at k={s['argmax']['k']}/d={s['argmax']['depth']}; k24/d3 {s['k24_d3']:.4f} "
                  f"+/- {s['k24_d3_sd']:.4f}; median {s['median']:.4f}; pooled k24/d3 {b['k24_d3_cell']['pooled_auc']:.4f}")
        elif part == "s2":
            b = part_s2(X, y, subjects, args)
            save("S2_nested_same_5fold", b, t0)
            print(f"  mean of folds {b['mean_fold_auc']:.4f} +/- {b['sd_fold_auc']:.4f}; pooled {b['pooled_auc']:.4f}")
        elif part in ("p63", "s1"):
            matched = part == "s1"
            b = loso_search(X, y, subjects, config.SEED, matched, args,
                            f"loso63_seed{config.SEED}_{'matched' if matched else 'faithful'}")
            save("S1_matched_ranker_LOSO63" if matched else "P63_nested_LOSO63", b, t0)
            if b is not None:
                nt, ft = b["nested_thr"], b["fold_thresholds"]
                print(f"  pooled AUC {b['pooled_auc']:.4f} CI [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]; acc/sens/spec "
                      f"{nt['acc']:.3f}/{nt['sens']:.3f}/{nt['spec']:.3f}; {b['n_distinct_cells']} cells; "
                      f"thr median {b['thr_median']:.3f}, mean {ft['mean']:.3f} +/- {ft['sd_ddof1']:.3f}, "
                      f"range {ft['min']:.3f}-{ft['max']:.3f}")
        elif part == "holdout":
            b = part_holdout(X, y, X_hold, y_hold)
            save("holdout_check", b, t0)
            print(f"  k {b['k']}, depth {b['depth']}, thr {b['threshold']:.3f}; "
                  + ", ".join(f"{s} P(AD) {v['p_ad']:.3f} (label {v['label']}, pred {v['pred']})"
                              for s, v in b["subjects"].items()))
        elif part == "seeds":
            block = res.get("seeds", {}).get("per_seed", {})
            for s in parse_seeds(args.seeds):
                ts = time.time()
                b = loso_search(X, y, subjects, s, False, args, f"loso63_seed{s}_faithful")
                if b is None:
                    continue
                keep = ("seed", "pooled_auc", "ci", "nested_thr", "chosen_k_depth", "n_distinct_cells", "thr_median")
                block[str(s)] = {k: b[k] for k in keep}
                block[str(s)]["runtime_s"] = round(time.time() - ts, 1)
                print(f"  seed {s}: pooled AUC {b['pooled_auc']:.4f}", flush=True)
            if block:
                auc42 = res.get("P63_nested_LOSO63", {}).get("pooled_auc")
                save("seeds", dict(protocol="P63 search at each seed (ranker RF, classifier RF and inner split); "
                                            "bootstrap CI seed 42; SD ddof 1",
                                   per_seed=block, summary=seed_summary(block, auc42)), t0)
                sm = res["seeds"]["summary"]
                print(f"  seeds {sm['seeds']}: mean {sm['mean']:.4f} SD {sm['sd_ddof1']} "
                      f"range {sm['min']:.4f}-{sm['max']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
