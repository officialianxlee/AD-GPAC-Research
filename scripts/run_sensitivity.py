#!/usr/bin/env python
"""Sensitivity analyses on the 63-subject development cohort (35 AD, 28 HC; sub-014 and sub-038 held out).

Subcommands (all use the fixed-depth nested pipeline, :func:`gpac.models.nested_cv`: depth-3 RF ranker and classifier,
k chosen from ``K_GRID`` by inner 5-fold CV, LOSO outer loop, the seed drives the inner split and both RFs):

``s4``  drop-pair: all 648 submitted features vs without the Theta-Beta or the Delta-Alpha blocks (seeds 0-9).
``s5``  importance structure at seed 42: pair shares among each LOSO fold's top-24 MDI features (count share and
        share of summed importance) and among the nested-selected top-k features.
``s6``  subject aggregation: (A) median / 10%-trimmed mean / mean with fixed aggregation (seed 42 + seeds 0-9);
        (B) aggregation chosen jointly with k in the inner CV (seed 42 + seeds 0-4).
``s7``  window count: (K1) bootstrap relative imprecision of subject medians; (K2) five draws of 15 windows per
        subject, each evaluated with the nested pipeline at seed 42.
``s8``  linked-ear reference: nested pipeline (seed 42 + seeds 0-9) and the 18-test group table on GPAC features
        extracted without average re-referencing.
``s9``  PAC-parameter variants of the matched-bandwidth MI (P0, B12, B24, LOG, W10): nested pipeline
        (seed 42 + seeds 0-9), Delta-Alpha rank-biserial r and window counts.

``--quick`` runs the reference seed only (seed 42; for s4, which has no seed-42 arm, seed 0). Full mode runs the seed
sweeps. ``--seeds`` overrides the seed list. Every finished unit (one nested run, one fold, one draw) is merged into
``results/run_sensitivity.json`` (section ``s4`` ... ``s9``) and written immediately, so long sweeps can be split over
several invocations. Seed-sweep summaries (mean, SD, deltas) are only written once the whole pre-specified seed set is
present.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gpac  # noqa: E402,F401  (sets single-threaded BLAS before numpy is imported)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut, StratifiedKFold  # noqa: E402

from gpac import config, data, models, stats  # noqa: E402
from gpac.metrics import bootstrap_auc_ci  # noqa: E402

SWEEP_SEEDS = list(range(10))           # robustness seeds of every sweep
S6_B_SWEEP_SEEDS = list(range(5))       # Part B used seeds 0-4 only (pre-specified protocol deviation)
S4_ARMS = {"FULL": None, "-Theta_Beta": "Theta_Beta_", "-Delta_Alpha": "Delta_Alpha_"}
S6_AGGS = ["median", "trim10", "mean"]  # also the inner-CV tie-break order of Part B
S7_N_BOOT, S7_N_DRAWS, S7_DRAW_SIZE = 500, 5, 15
S9_VARIANTS = ["P0", "B12", "B24", "LOG", "W10"]
TIE_TOL = models.TIE_TOL


# ================================================================================================ helpers
def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = dict(python=sys.version.split()[0])
    for name, dist in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                       ("pywt", "PyWavelets"), ("mne", "mne"), ("joblib", "joblib")):
        try:
            out[name] = version(dist)
        except PackageNotFoundError:
            out[name] = None
    return out


def parse_seeds(text: str) -> list[int]:
    """``"0-9"``, ``"42,0,1"`` or a mix (``"42,0-4"``)."""
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part[1:]:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def auc(y, p) -> float:
    return float(roc_auc_score(np.asarray(y), p))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class Store:
    """Section of ``results/run_sensitivity.json``: ``runs`` (finished units) and ``summary`` (derived)."""

    def __init__(self, path: Path, section: str, summarize, fresh: bool = False, settings: dict | None = None):
        self.path, self.section, self.summarize = Path(path), section, summarize
        self.doc = json.loads(self.path.read_text()) if self.path.exists() else {}
        sec = self.doc.get(section, {})
        self.runs = {} if fresh else dict(sec.get("runs", {}))
        self.settings = settings or {}

    def put(self, key: str, value) -> None:
        self.runs[str(key)] = jsonable(value)
        self.write()

    def has(self, key: str) -> bool:
        return str(key) in self.runs

    def write(self) -> None:
        self.doc["versions"] = versions()
        self.doc[self.section] = dict(settings=self.settings, runs=self.runs, summary=jsonable(self.summarize(self.runs)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.doc, indent=1))
        os.replace(tmp, self.path)


def nested_auc(X: pd.DataFrame, y: pd.Series, seed: int, n_jobs: int) -> tuple[float, np.ndarray, models.NestedResult]:
    r = models.nested_cv(X.values, y.values, list(X.columns), seed=seed, depth=3, n_jobs=n_jobs)
    return auc(y, r.oof), r.oof, r


def sweep_stats(v: np.ndarray) -> dict:
    return dict(mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max())


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================================== s4 drop-pair
def s4_summary(runs: dict) -> dict:
    out = {arm: dict(per_seed={k.split("|")[1]: v["auc"] for k, v in runs.items() if k.split("|")[0] == arm},
                     n_features=next((v["n_features"] for k, v in runs.items() if k.split("|")[0] == arm), None))
           for arm in S4_ARMS}
    complete = all(f"{a}|{s}" in runs for a in S4_ARMS for s in SWEEP_SEEDS)
    if complete:
        full = np.array([runs[f"FULL|{s}"]["auc"] for s in SWEEP_SEEDS])
        for arm in S4_ARMS:
            v = np.array([runs[f"{arm}|{s}"]["auc"] for s in SWEEP_SEEDS]); d = v - full
            out[arm].update(mean=v.mean(), sd=v.std(ddof=1), per_seed=v.tolist(), delta_mean=d.mean(),
                            delta_sd=d.std(ddof=1) if arm != "FULL" else 0.0, delta_min=d.min(), delta_max=d.max(),
                            n_neg=int((d < 0).sum()))
    out["sweep_complete"] = complete
    return out


def run_s4(a) -> None:
    seeds = parse_seeds(a.seeds) if a.seeds else ([0] if a.quick else SWEEP_SEEDS)
    st = Store(a.out, "s4", s4_summary, a.fresh, dict(features="submitted", cohort=63, seeds_swept=SWEEP_SEEDS))
    _, X, y = data.load_subjects(a.feature_dir, drop_nan=True)
    X, y = data.cohort63(X, y)
    for seed in seeds:
        for arm in (a.arms.split(",") if a.arms else S4_ARMS):
            key = f"{arm}|{seed}"
            if st.has(key) and not a.redo:
                continue
            Xa = X if S4_ARMS[arm] is None else X[[c for c in X.columns if not c.startswith(S4_ARMS[arm])]]
            t = time.time(); v, _, _ = nested_auc(Xa, y, seed, a.n_jobs)
            st.put(key, dict(auc=v, n_features=Xa.shape[1]))
            log(f"s4 {arm} seed {seed}: AUC {v!r} ({Xa.shape[1]} features, {time.time() - t:.0f} s)")


# ============================================================================= s5 importance structure
def _s5_fold(X: np.ndarray, y: np.ndarray, cols: list[str], tr: np.ndarray, seed: int):
    t = models.importance_table(X[tr], y[tr], cols, models.rf_params(3, seed), 1).head(24)
    t["pair"] = t.Feature.map(stats.pair_of)
    sh = t.groupby("pair").Importance.sum()
    return t.Feature.tolist(), (sh / sh.sum()).to_dict()


def s5_summary(runs: dict) -> dict:
    out = {}
    if "nested" in runs:
        out.update(runs["nested"])
    if "top24" in runs:
        out.update(runs["top24"])
    if out:
        out["note"] = ("share_nested_topk_pct (pair share among each fold's nested-selected top-k) was not validated "
                       "against the original 65-subject analysis and is not interpreted; count_top24, "
                       "share_count_top24_pct and share_importance_top24_pct are the reported metrics.")
    return out


def run_s5(a) -> None:
    seed = config.SEED
    st = Store(a.out, "s5", s5_summary, a.fresh, dict(features="submitted", cohort=63, seed=seed, top=24))
    _, X, y = data.load_subjects(a.feature_dir, drop_nan=False)
    X, y = data.cohort63(X, y)
    cols = list(X.columns)
    t = time.time()
    folds = Parallel(n_jobs=a.n_jobs)(delayed(_s5_fold)(X.values, y.values, cols, tr, seed)
                                      for tr, _ in LeaveOneOut().split(X))
    cnt24 = pd.Series({p: np.mean([sum(stats.pair_of(f) == p for f in s) for s, _ in folds]) for p in config.PAIRS})
    imp24 = pd.DataFrame([{p: d.get(p, 0.0) for p in config.PAIRS} for _, d in folds]).mean()
    st.put("top24", dict(count_top24=cnt24.to_dict(), share_count_top24_pct=(100 * cnt24 / 24).to_dict(),
                         share_importance_top24_pct=(100 * imp24).to_dict()))
    log(f"s5 top-24 shares done ({time.time() - t:.0f} s)")
    if a.skip_nested:
        return
    t = time.time(); v, _, r = nested_auc(X, y, seed, a.n_jobs)
    sel = pd.DataFrame([{p: sum(stats.pair_of(f) == p for f in s) / len(s) for p in config.PAIRS} for s in r.selected])
    st.put("nested", dict(auc=v, share_nested_topk_pct=(100 * sel.mean()).to_dict(), k_median=float(np.median(r.chosen_k))))
    log(f"s5 nested seed {seed}: AUC {v!r} ({time.time() - t:.0f} s)")


# ============================================================================= s6 aggregation
def s6_views(feature_dir) -> tuple[dict, np.ndarray, list[str]]:
    """Subject matrices for each aggregation (63 subjects, rows in the order of the median matrix)."""
    W = data.drop_nan_blocks(data.load_windows(feature_dir))
    feats = data.feature_columns(W)
    Xs = {agg: data.cohort63(*data.aggregate(W, agg))[0] for agg in S6_AGGS}
    _, y = data.aggregate(W, "median")
    idx = Xs["median"].index
    return {agg: Xs[agg].loc[idx].values for agg in S6_AGGS}, y.loc[idx].values, feats


def _s6_b_fold(Xs: dict, y: np.ndarray, cols: list[str], seed: int, te: int) -> dict:
    """One LOSO fold with the aggregation chosen jointly with k by inner CV.

    Ties go to the earlier aggregation (median, trim10, mean), then the smaller k.
    """
    ci = {c: i for i, c in enumerate(cols)}
    tr = np.array([i for i in range(len(y)) if i != te]); ytr = y[tr]
    params = models.rf_params(3, seed)
    grid = [(agg, k) for agg in S6_AGGS for k in config.K_GRID]
    oof = {g: np.zeros(len(tr)) for g in grid}
    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, ytr):
        for agg in S6_AGGS:
            Xa = Xs[agg][tr]
            order = models.rank_features(Xa[itr], ytr[itr], cols, params, "mdi", 1)
            for k in config.K_GRID:
                idx = [ci[c] for c in order[:k]]
                clf = RandomForestClassifier(**params, n_jobs=1).fit(Xa[itr][:, idx], ytr[itr])
                oof[(agg, k)][ite] = clf.predict_proba(Xa[ite][:, idx])[:, 1]
    aucs = {g: roc_auc_score(ytr, oof[g]) for g in grid}
    best = max(aucs.values())
    agg, k = min((g for g in grid if aucs[g] >= best - TIE_TOL), key=lambda g: (S6_AGGS.index(g[0]), g[1]))
    Xa = Xs[agg]
    order = models.rank_features(Xa[tr], ytr, cols, params, "mdi", 1)
    idx = [ci[c] for c in order[:k]]
    clf = RandomForestClassifier(**params, n_jobs=1).fit(Xa[tr][:, idx], ytr)
    return dict(p=float(clf.predict_proba(Xa[[te]][:, idx])[0, 1]), agg=agg, k=k)


def s6_summary(runs: dict, n: int = 63) -> dict:
    y = np.array(runs["y"]) if "y" in runs else None
    A = {}
    for agg in S6_AGGS:
        r = A[agg] = {}
        if f"A|{agg}|42" in runs:
            r.update(seed42=runs[f"A|{agg}|42"]["auc"], ci42=runs[f"A|{agg}|42"]["ci"])
        if all(f"A|{agg}|{s}" in runs for s in SWEEP_SEEDS):
            r.update(sweep_stats(np.array([runs[f"A|{agg}|{s}"]["auc"] for s in SWEEP_SEEDS])))
    B, done = {}, {}
    for s in [42] + S6_B_SWEEP_SEEDS:
        keys = [f"B|{s}|{te}" for te in range(n)]
        if y is not None and all(k in runs for k in keys):
            done[s] = [runs[k] for k in keys]
    if 42 in done:
        p = np.array([r["p"] for r in done[42]])
        B.update(seed42=auc(y, p), ci42=bootstrap_auc_ci(y, p),
                 agg_counts42={agg: sum(r["agg"] == agg for r in done[42]) for agg in S6_AGGS})
    if all(s in done for s in S6_B_SWEEP_SEEDS):
        sa = np.array([auc(y, np.array([r["p"] for r in done[s]])) for s in S6_B_SWEEP_SEEDS])
        B.update(sweep_stats(sa), agg_counts_seeds0_4={agg: sum(r["agg"] == agg for s in S6_B_SWEEP_SEEDS for r in done[s])
                                                       for agg in S6_AGGS})
    return dict(A=A, B=B)


def run_s6(a) -> None:
    seeds_a = parse_seeds(a.seeds) if a.seeds else ([42] if a.quick else [42] + SWEEP_SEEDS)
    seeds_b = parse_seeds(a.seeds) if a.seeds else ([42] if a.quick else [42] + S6_B_SWEEP_SEEDS)
    st = Store(a.out, "s6", s6_summary, a.fresh, dict(features="submitted", cohort=63, aggregations=S6_AGGS))
    t = time.time(); Xs, y, cols = s6_views(a.feature_dir)
    assert len(y) == 63
    log(f"s6 aggregated views built ({time.time() - t:.0f} s)")
    if "y" not in st.runs:
        st.put("y", y.tolist())
    if a.part in ("A", "both"):
        for seed in seeds_a:
            for agg in (a.aggs.split(",") if a.aggs else S6_AGGS):
                key = f"A|{agg}|{seed}"
                if st.has(key) and not a.redo:
                    continue
                t = time.time()
                r = models.nested_cv(Xs[agg], y, cols, seed=seed, depth=3, n_jobs=a.n_jobs)
                out = dict(auc=auc(y, r.oof))
                if seed == 42:
                    out["ci"] = bootstrap_auc_ci(y, r.oof)
                st.put(key, out)
                log(f"s6 A {agg} seed {seed}: AUC {out['auc']!r} ({time.time() - t:.0f} s)")
    if a.part in ("B", "both"):
        lo, hi = (int(v) for v in a.b_folds.split(":")) if a.b_folds else (0, len(y))
        for seed in seeds_b:
            todo = [te for te in range(lo, hi) if a.redo or not st.has(f"B|{seed}|{te}")]
            t = time.time()
            for i in range(0, len(todo), 2 * a.n_jobs):       # persist every 2 x n_jobs folds
                chunk = todo[i:i + 2 * a.n_jobs]
                res = Parallel(n_jobs=a.n_jobs, batch_size=1)(delayed(_s6_b_fold)(Xs, y, cols, seed, te) for te in chunk)
                for te, r in zip(chunk, res):
                    st.runs[f"B|{seed}|{te}"] = jsonable(r)
                st.write()
            log(f"s6 B seed {seed}: folds {lo}-{hi - 1} done ({time.time() - t:.0f} s)")


# ============================================================================= s7 window count
def _s7_k1(W: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Relative imprecision RI = bootstrap SE of a subject's median / between-subject SD, median over features."""
    from scipy.stats import spearmanr
    feats = list(X.columns)
    bsd = X[feats].std(ddof=1)
    feats = [f for f in feats if bsd[f] > 0]; bsd = bsd[feats]
    da_cols = [c for c in feats if c.startswith("Delta_Alpha_Mean_")]
    da_between = stats.pair_strength(X).std(ddof=1)
    rng = np.random.default_rng(config.SEED); rows = []   # one stream, consumed in subject order
    for s, d in W.groupby("Subject"):
        Av = d[feats].values; n = len(Av)
        meds = np.stack([np.median(Av[rng.integers(0, n, n)], axis=0) for _ in range(S7_N_BOOT)])
        se = meds.std(axis=0, ddof=1)
        da = np.array([m[[feats.index(c) for c in da_cols]].mean() for m in meds])
        rows.append(dict(subject=s, n_windows=n, ri=float(np.median(se / bsd.values)), ri_da=float(da.std(ddof=1) / da_between)))
    k1 = pd.DataFrame(rows)
    rho, p = spearmanr(k1.n_windows, k1.ri); rho_da, p_da = spearmanr(k1.n_windows, k1.ri_da)
    return dict(n=len(k1), n_features=len(feats), win_min=int(k1.n_windows.min()), win_max=int(k1.n_windows.max()),
                ri_median=float(k1.ri.median()), ri_min=float(k1.ri.min()), ri_max=float(k1.ri.max()),
                frac_ri_lt_05=float((k1.ri < 0.5).mean()), spearman=[float(rho), float(p)],
                ri_da_median=float(k1.ri_da.median()), ri_da_max=float(k1.ri_da.max()),
                frac_ri_da_lt_05=float((k1.ri_da < 0.5).mean()), spearman_da=[float(rho_da), float(p_da)])


def _s7_k2(W: pd.DataFrame, X_all: pd.DataFrame, y: pd.Series, draw: int, n_jobs: int) -> dict:
    """Median of 15 randomly drawn windows per subject (``DataFrame.sample(random_state=draw)``), nested seed 42."""
    feats = list(X_all.columns)
    sub = pd.concat([d.sample(S7_DRAW_SIZE, random_state=draw) for _, d in W.groupby("Subject")])
    X = sub.groupby("Subject")[feats].median().loc[y.index]
    v, oof, _ = nested_auc(X, y, config.SEED, n_jobs)
    s = stats.pair_strength(X)
    return dict(draw=draw, auc=v, ci=bootstrap_auc_ci(y.values, oof),
                da_r=stats.rank_biserial(s[y == 1].values, s[y == 0].values))


def s7_summary(runs: dict) -> dict:
    return dict(k1=runs.get("k1"), k2=[runs[k] for k in sorted((k for k in runs if k.startswith("k2|")),
                                                              key=lambda k: int(k.split("|")[1]))],
                reference=runs.get("reference"))


def run_s7(a) -> None:
    draws = [int(d) for d in a.draws.split(",")] if a.draws else list(range(S7_N_DRAWS))
    st = Store(a.out, "s7", s7_summary, a.fresh, dict(features="submitted", cohort=63, n_boot=S7_N_BOOT,
                                                       draw_size=S7_DRAW_SIZE, nested_seed=config.SEED))
    W, X, y = data.load_subjects(a.feature_dir, drop_nan=True)
    X, y = data.cohort63(X, y)
    W = W[W.Subject.isin(y.index)]
    s_all = stats.pair_strength(X)
    st.put("reference", dict(da_r=stats.rank_biserial(s_all[y == 1].values, s_all[y == 0].values),
                             note="all windows; the all-window nested AUC is the fixed-depth seed-42 result"))
    if not a.skip_k1 and (a.redo or not st.has("k1")):
        t = time.time(); st.put("k1", _s7_k1(W, X, y)); log(f"s7 K1 done ({time.time() - t:.0f} s)")
    for d in draws:
        if st.has(f"k2|{d}") and not a.redo:
            continue
        t = time.time(); r = _s7_k2(W, X, y, d, a.n_jobs); st.put(f"k2|{d}", r)
        log(f"s7 K2 draw {d}: AUC {r['auc']!r} ({time.time() - t:.0f} s)")


# ============================================================================= s8 linked-ear reference
def default_linked_ear_dir() -> Path:
    return Path(os.environ.get("GPAC_LINKED_EAR_DIR") or config.REPO_ROOT / "gpac_features_linkedear")


def s8_summary(runs: dict) -> dict:
    out = dict(seed42=runs.get("42"), group_table=runs.get("group_table"))
    if all(str(s) in runs for s in SWEEP_SEEDS):
        v = np.array([runs[str(s)]["auc"] for s in SWEEP_SEEDS])
        out["seeds"] = dict(sweep_stats(v), per_seed=v.tolist())
    return out


def run_s8(a) -> None:
    seeds = parse_seeds(a.seeds) if a.seeds else ([42] if a.quick else [42] + SWEEP_SEEDS)
    st = Store(a.out, "s8", s8_summary, a.fresh, dict(features="submitted extraction, linked-ear reference", cohort=63))
    W = data.load_windows(a.feature_dir or default_linked_ear_dir())
    X, y = data.aggregate(W, "median")
    # Same subjects as the average-reference features (the original intersected the two subject indices).
    Xref, _ = data.aggregate(data.load_windows(a.reference_dir), "median")
    common = X.index.intersection(Xref.index)
    X, y = data.cohort63(X.loc[common], y.loc[common])
    if a.redo or not st.has("group_table"):
        t = stats.group_table(data.windows63(W), "median")
        st.put("group_table", t.to_dict(orient="records"))
    for seed in seeds:
        if st.has(str(seed)) and not a.redo:
            continue
        t = time.time(); v, oof, _ = nested_auc(X, y, seed, a.n_jobs)
        out = dict(seed=seed, n=len(y), auc=v)
        if seed == 42:
            out["ci"] = bootstrap_auc_ci(y.values, oof)
        st.put(str(seed), out)
        log(f"s8 seed {seed}: AUC {v!r} ({time.time() - t:.0f} s)")


# ============================================================================= s9 PAC-parameter variants
def s9_summary(runs: dict) -> dict:
    out = {}
    full = lambda v: all(f"{v}|{s}" in runs for s in SWEEP_SEEDS)  # noqa: E731
    for v in S9_VARIANTS:
        r = dict(runs.get(f"desc|{v}", {}))
        if f"{v}|42" in runs:
            r.update(seed42=runs[f"{v}|42"]["auc"], ci42=runs[f"{v}|42"]["ci"], n_features=runs[f"{v}|42"]["n_features"])
        if full(v):
            a = np.array([runs[f"{v}|{s}"]["auc"] for s in SWEEP_SEEDS])
            r.update(sweep_stats(a), per_seed=a.tolist())
            if full("P0"):
                d = a - np.array([runs[f"P0|{s}"]["auc"] for s in SWEEP_SEEDS])
                r.update(delta_mean=d.mean(), delta_sd=d.std(ddof=1) if v != "P0" else 0.0)
        if r:
            out[v] = r
    return out


def run_s9(a) -> None:
    seeds = parse_seeds(a.seeds) if a.seeds else ([42] if a.quick else [42] + SWEEP_SEEDS)
    variants = a.variants.split(",") if a.variants else S9_VARIANTS
    st = Store(a.out, "s9", s9_summary, a.fresh, dict(features="matched-bandwidth MI variants", cohort=63))
    root = Path(a.variants_dir) if a.variants_dir else config.MB_DIR / "variants"
    for v in variants:
        W, X, y = data.load_subjects(root / v, drop_nan=True)
        X, y = data.cohort63(X, y)
        W = W[W.Subject.isin(y.index)]
        if a.redo or not st.has(f"desc|{v}"):
            da = stats.pair_strength(X); a1, h0 = da[y == 1].values, da[y == 0].values
            nw = W.groupby("Subject").size()
            st.put(f"desc|{v}", dict(n_features=X.shape[1], da_r=stats.rank_biserial(a1, h0),
                                     da_r_ci=list(stats.boot_rb_ci(a1, h0)), windows_min=int(nw.min()),
                                     windows_max=int(nw.max())))
        for seed in seeds:
            if st.has(f"{v}|{seed}") and not a.redo:
                continue
            t = time.time(); auc_v, oof, _ = nested_auc(X, y, seed, a.n_jobs)
            out = dict(auc=auc_v, n_features=X.shape[1])
            if seed == 42:
                out["ci"] = bootstrap_auc_ci(y.values, oof)
            st.put(f"{v}|{seed}", out)
            log(f"s9 {v} seed {seed}: AUC {auc_v!r} ({X.shape[1]} features, {time.time() - t:.0f} s)")


# ================================================================================================ CLI
def main(argv=None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=config.RESULTS_DIR / "run_sensitivity.json",
                        help="results JSON (finished units are merged into its section)")
    common.add_argument("--n-jobs", type=int, default=config.N_JOBS, help="joblib workers (outer folds)")
    common.add_argument("--quick", action="store_true", help="reference seed only (seed 42; s4: seed 0)")
    common.add_argument("--seeds", help="override the seed list, e.g. '0-9' or '42,0,1'")
    common.add_argument("--redo", action="store_true", help="recompute units already in the results file")
    common.add_argument("--fresh", action="store_true", help="discard this section's stored units first")

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("s4", parents=[common], help="drop-pair")
    p.add_argument("--feature-dir", default=None, help="submitted GPAC features (default: config.FEATURE_DIR)")
    p.add_argument("--arms", help=f"subset of {','.join(S4_ARMS)}")
    p.set_defaults(fn=run_s4)
    p = sub.add_parser("s5", parents=[common], help="importance structure (seed 42)")
    p.add_argument("--feature-dir", default=None)
    p.add_argument("--skip-nested", action="store_true", help="only the top-24 shares (no nested run)")
    p.set_defaults(fn=run_s5)
    p = sub.add_parser("s6", parents=[common], help="subject aggregation")
    p.add_argument("--feature-dir", default=None)
    p.add_argument("--part", choices=["A", "B", "both"], default="both")
    p.add_argument("--aggs", help=f"Part A subset of {','.join(S6_AGGS)}")
    p.add_argument("--b-folds", help="Part B LOSO fold range 'lo:hi' (to split a run over several calls)")
    p.set_defaults(fn=run_s6)
    p = sub.add_parser("s7", parents=[common], help="window count")
    p.add_argument("--feature-dir", default=None)
    p.add_argument("--draws", help="K2 draws, e.g. '0,1' (default 0-4)")
    p.add_argument("--skip-k1", action="store_true")
    p.set_defaults(fn=run_s7)
    p = sub.add_parser("s8", parents=[common], help="linked-ear reference")
    p.add_argument("--feature-dir", default=None,
                   help="linked-ear GPAC features (default: $GPAC_LINKED_EAR_DIR or <repo>/gpac_features_linkedear)")
    p.add_argument("--reference-dir", default=None, help="average-reference features, for the subject intersection")
    p.set_defaults(fn=run_s8)
    p = sub.add_parser("s9", parents=[common], help="PAC-parameter variants")
    p.add_argument("--variants-dir", default=None, help="folder with P0/ B12/ B24/ LOG/ W10/ (default: config.MB_DIR/variants)")
    p.add_argument("--variants", help=f"subset of {','.join(S9_VARIANTS)}")
    p.set_defaults(fn=run_s9)
    a = ap.parse_args(argv)
    if a.n_jobs > 4:
        log(f"note: n_jobs {a.n_jobs} > 4")
    a.fn(a)
    log(f"wrote section {a.cmd} of {a.out.name}")


if __name__ == "__main__":
    main()
