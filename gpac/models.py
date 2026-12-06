"""Random-forest ranking and the nested evaluation pipelines.

Three evaluation families, each a direct consolidation of the original code:

* **77-configuration search** (:func:`nested_search`, :func:`apparent_grid`): the submitted k x depth grid
  (k = 20..30 top features, RF depth 2..8, features ranked by a depth-2 RF). ``apparent_grid`` is the original,
  leaky protocol (ranking on all subjects, mean of 5 fold AUCs); ``nested_search`` runs the same search inside
  every outer training set.
* **Fixed-depth nested pipeline** (:func:`nested_cv`): depth-3 RF, k chosen from ``K_GRID`` (4..648) by inner CV,
  ranker = classifier parameters.
* **Classifier comparison** (:func:`classifier_outer_fold`, :func:`model_nested_loso`): SVM / LR / k-NN / tuned
  XGBoost / RF with a joint (k, hyper-parameter) inner search, and DT / XGBoost used as their own rankers.

Conventions kept from the originals (all load-bearing for exact reproduction):

* ranking = ``np.argsort(-importances, kind="stable")``: ties (many exact-zero importances) keep CSV column order;
* inner CV = ``StratifiedKFold(5, shuffle=True, random_state=seed)``; the same seed is the RF ``random_state``;
* inner ties go to the smaller k (then the smaller depth / the earlier hyper-parameter), tolerance 1e-12;
* the threshold is Youden's J on the inner out-of-fold predictions of the chosen configuration;
* every estimator inside the CV uses ``n_jobs=1``; parallelism is over outer folds only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

from . import config
from .config import K_GRID, SEARCH_D_GRID, SEARCH_K_GRID, SEARCH_RANKER_DEPTH, SEED
from .metrics import bootstrap_auc_ci, threshold_metrics, youden_threshold

TIE_TOL = 1e-12


# ================================================================================================ RF basics
def rf_params(depth: int | None = 3, seed: int = SEED, n_estimators: int = 100) -> dict:
    """RandomForest parameters used throughout (balanced class weights)."""
    return dict(n_estimators=n_estimators, max_depth=depth, random_state=seed, class_weight="balanced")


def make_rf(depth: int | None = 3, seed: int = SEED, n_jobs: int = 1, n_estimators: int = 100) -> RandomForestClassifier:
    return RandomForestClassifier(**rf_params(depth, seed, n_estimators), n_jobs=n_jobs)


def rank_order(X: np.ndarray, y: np.ndarray, depth: int, seed: int = SEED) -> np.ndarray:
    """Column indices ordered by RF MDI importance (stable argsort; ties keep column order)."""
    imp = make_rf(depth, seed).fit(X, y).feature_importances_
    return np.argsort(-imp, kind="stable")


def rank_features(X: np.ndarray, y: np.ndarray, cols: list[str], params: dict, method: str = "mdi",
                  n_jobs: int = 1, perm_seed: int = SEED) -> list[str]:
    """Feature names ordered by importance of an RF fitted with ``params`` (MDI by default)."""
    rf = RandomForestClassifier(**params, n_jobs=n_jobs).fit(X, y)
    if method == "mdi":
        imp = rf.feature_importances_
    elif method == "perm":
        imp = permutation_importance(rf, X, y, n_repeats=10, random_state=perm_seed,
                                     scoring="roc_auc", n_jobs=n_jobs).importances_mean
    else:
        raise ValueError(method)
    order = np.argsort(-imp, kind="stable")
    return [cols[i] for i in order]


def importance_table(X, y, cols, params: dict, n_jobs: int = 1) -> pd.DataFrame:
    """MDI importance of every feature, sorted descending (stable)."""
    rf = RandomForestClassifier(**params, n_jobs=n_jobs).fit(X, y)
    t = pd.DataFrame({"Feature": cols, "Importance": rf.feature_importances_})
    return t.sort_values("Importance", ascending=False, kind="stable").reset_index(drop=True)


# ================================================================================ 77-configuration search
def apparent_grid(X: np.ndarray, y: np.ndarray, seed: int = SEED, k_grid=SEARCH_K_GRID, d_grid=SEARCH_D_GRID,
                  n_jobs: int = 1) -> dict[tuple[int, int], float]:
    """The submitted (leaky) grid search: one depth-2 MDI ranking on all subjects, then for every (k, depth) the
    mean AUC over the 5 folds of ``StratifiedKFold(5, shuffle=True, random_state=seed)``.

    Feature ranking, k and depth all see the test folds, so the best cell (0.949) is an apparent AUC.
    """
    order = np.argsort(-make_rf(SEARCH_RANKER_DEPTH, seed, n_jobs).fit(X, y).feature_importances_, kind="stable")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    out = {}
    for k in k_grid:
        idx = order[:k]
        for d in d_grid:
            out[(k, d)] = float(np.mean([roc_auc_score(y[te], make_rf(d, seed, n_jobs).fit(X[tr][:, idx], y[tr])
                                                       .predict_proba(X[te][:, idx])[:, 1]) for tr, te in folds]))
    return out


def summarize_grid(g: dict[tuple[int, int], float]) -> dict:
    best = max(g, key=g.get)
    v = np.array(list(g.values()))
    return dict(max=g[best], argmax=dict(k=best[0], depth=best[1]), k24_d3=g.get((24, 3)),
                median=float(np.median(v)), min=float(v.min()))


def search_inner_select(Xtr: np.ndarray, ytr: np.ndarray, seed: int = SEED, matched: bool = False,
                        k_grid=SEARCH_K_GRID, d_grid=SEARCH_D_GRID) -> tuple[int, int, float]:
    """Choose (k, depth) by inner 5-fold CV inside one outer training set.

    ``matched=False``: the submitted design, one depth-2 ranker per inner fold shared by all depths.
    ``matched=True``: the ranker depth equals the classifier depth.
    Ties go to the smaller k, then the smaller depth. Returns ``(k, depth, youden_threshold)``.
    """
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = {(k, d): np.zeros(len(ytr)) for k in k_grid for d in d_grid}
    for itr, ite in skf.split(Xtr, ytr):
        if matched:
            orders = {d: rank_order(Xtr[itr], ytr[itr], d, seed) for d in d_grid}
        else:
            o = rank_order(Xtr[itr], ytr[itr], SEARCH_RANKER_DEPTH, seed)
            orders = {d: o for d in d_grid}
        for k in k_grid:
            for d in d_grid:
                idx = orders[d][:k]
                oof[(k, d)][ite] = make_rf(d, seed).fit(Xtr[itr][:, idx], ytr[itr]).predict_proba(Xtr[ite][:, idx])[:, 1]
    aucs = {kd: roc_auc_score(ytr, p) for kd, p in oof.items()}
    best = max(aucs.values())
    k, d = min(kd for kd, a in aucs.items() if a >= best - TIE_TOL)  # ties: smaller k, then smaller depth
    return k, d, youden_threshold(ytr, oof[(k, d)])


def search_outer_fold(X, y, tr, te, seed: int = SEED, matched: bool = False, k_grid=SEARCH_K_GRID,
                      d_grid=SEARCH_D_GRID):
    """One outer fold of the nested search. Returns ``(te, p_test, k, depth, threshold)``."""
    k, d, thr = search_inner_select(X[tr], y[tr], seed, matched, k_grid, d_grid)
    idx = rank_order(X[tr], y[tr], d if matched else SEARCH_RANKER_DEPTH, seed)[:k]
    p = make_rf(d, seed).fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
    return te, p, k, d, thr


def fit_search_final(X: np.ndarray, y: np.ndarray, seed: int = SEED, matched: bool = False,
                     k_grid=SEARCH_K_GRID, d_grid=SEARCH_D_GRID):
    """Run the inner search on all of ``X`` and fit the final model (used for the hold-out check).

    Returns ``(model, feature_index, k, depth, threshold)``.
    """
    k, d, thr = search_inner_select(X, y, seed, matched, k_grid, d_grid)
    idx = rank_order(X, y, d if matched else SEARCH_RANKER_DEPTH, seed)[:k]
    return make_rf(d, seed).fit(X[:, idx], y), idx, k, d, thr


@dataclass
class SearchResult:
    oof: np.ndarray            # out-of-fold P(AD), one per subject
    thr_of: np.ndarray         # threshold of each subject's outer fold
    fold_of: np.ndarray        # outer-fold index of each subject
    chosen: list               # (k, depth, threshold) per outer fold, in fold order


def nested_search(X: np.ndarray, y: np.ndarray, splits=None, seed: int = SEED, matched: bool = False,
                  n_jobs: int = config.N_JOBS, k_grid=SEARCH_K_GRID, d_grid=SEARCH_D_GRID) -> SearchResult:
    """The 77-configuration search nested in an outer CV (default LOSO)."""
    if splits is None:
        splits = list(LeaveOneOut().split(X))
    out = Parallel(n_jobs=n_jobs)(delayed(search_outer_fold)(X, y, tr, te, seed, matched, k_grid, d_grid)
                                  for tr, te in splits)
    return collect_search(len(y), out)


def collect_search(n: int, fold_outputs) -> SearchResult:
    """Assemble :func:`search_outer_fold` outputs (in fold order) into a :class:`SearchResult`."""
    oof = np.zeros(n); thr_of = np.zeros(n); fold_of = np.zeros(n, int); chosen = []
    for f, (te, p, k, d, thr) in enumerate(fold_outputs):
        oof[te] = p; thr_of[te] = thr; fold_of[te] = f; chosen.append((k, d, thr))
    return SearchResult(oof, thr_of, fold_of, chosen)


def summarize_search(y: np.ndarray, r: SearchResult, ci_seed: int = SEED) -> dict:
    """Pooled AUC, bootstrap CI, nested-threshold metrics, chosen cells, median threshold (+ fold AUCs for k-fold)."""
    pred = (r.oof >= r.thr_of).astype(float)
    out = dict(pooled_auc=roc_auc_score(y, r.oof), ci=bootstrap_auc_ci(y, r.oof, seed=ci_seed),
               nested_thr=threshold_metrics(y, pred, 0.5),
               chosen_k_depth=pd.Series([f"k={k},d={d}" for k, d, _ in r.chosen]).value_counts().to_dict(),
               n_distinct_cells=len({(k, d) for k, d, _ in r.chosen}),
               thr_median=float(np.median([t for *_, t in r.chosen])))
    if len(np.unique(r.fold_of)) < len(y):
        fa = [roc_auc_score(y[r.fold_of == f], r.oof[r.fold_of == f]) for f in np.unique(r.fold_of)]
        out.update(fold_auc=fa, mean_fold_auc=float(np.mean(fa)), sd_fold_auc=float(np.std(fa)))  # SD ddof 0
    return out


# ============================================================================= fixed-depth nested pipeline
@dataclass
class NestedResult:
    oof: np.ndarray
    fold_of: np.ndarray
    chosen_k: list = field(default_factory=list)
    thresholds: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    inner_auc_by_k: list = field(default_factory=list)

    def subject_thresholds(self) -> np.ndarray:
        return np.array([self.thresholds[f] for f in self.fold_of])


def _fixed_inner_select(Xtr, ytr, cols, k_grid, ranker: dict, clf: dict, method, seed, n_inner):
    """Choose k by inner CV; ranking is recomputed inside every inner training fold."""
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    oof = {k: np.zeros(len(ytr)) for k in k_grid}
    col_idx = {c: i for i, c in enumerate(cols)}
    for itr, ite in skf.split(Xtr, ytr):
        order = rank_features(Xtr[itr], ytr[itr], cols, ranker, method, 1)
        for k in k_grid:
            idx = [col_idx[c] for c in order[:k]]
            m = RandomForestClassifier(**clf, n_jobs=1).fit(Xtr[itr][:, idx], ytr[itr])
            oof[k][ite] = m.predict_proba(Xtr[ite][:, idx])[:, 1]
    aucs = {k: roc_auc_score(ytr, oof[k]) for k in k_grid}
    best = max(aucs.values())
    k_best = min(k for k in k_grid if aucs[k] >= best - TIE_TOL)  # ties -> smaller k
    return k_best, aucs, youden_threshold(ytr, oof[k_best])


def fixed_outer_fold(X, y, cols, tr, te, k_grid, ranker: dict, clf: dict, method="mdi", n_inner=5,
                     seed=SEED, fixed_k: int | None = None):
    """One outer fold of :func:`nested_cv`. Returns ``(p_test, k, threshold, selected_names, inner_aucs)``."""
    col_idx = {c: i for i, c in enumerate(cols)}
    if fixed_k is None:
        k, aucs, thr = _fixed_inner_select(X[tr], y[tr], cols, k_grid, ranker, clf, method, seed, n_inner)
    else:
        k, aucs, thr = fixed_k, {}, 0.5
    order = rank_features(X[tr], y[tr], cols, ranker, method, 1)
    idx = [col_idx[c] for c in order[:k]]
    m = RandomForestClassifier(**clf, n_jobs=1).fit(X[tr][:, idx], y[tr])
    return m.predict_proba(X[te][:, idx])[:, 1], k, thr, order[:k], aucs


def nested_cv(X: np.ndarray, y: np.ndarray, cols: list[str], outer=None, k_grid=K_GRID, seed: int = SEED,
              depth: int | None = 3, ranker: dict | None = None, clf: dict | None = None, method: str = "mdi",
              n_inner: int = 5, n_jobs: int = config.N_JOBS, fixed_k: int | None = None) -> NestedResult:
    """Fixed-depth nested pipeline: ranking, k and threshold are all chosen inside each outer training set.

    ``outer`` defaults to LOSO. ``ranker`` and ``clf`` default to :func:`rf_params` ``(depth, seed)``: the ranker
    matches the classifier and the seed drives the inner split and both RFs, as in every original caller.
    If ``fixed_k`` is given, k is not tuned (ranking is still nested) and the threshold is 0.5.
    With ``method="perm"`` the permutation-importance seed is fixed at 42, as in the original.
    """
    if outer is None:
        outer = LeaveOneOut()
    ranker = rf_params(depth, seed) if ranker is None else ranker
    clf = rf_params(depth, seed) if clf is None else clf
    res = NestedResult(oof=np.zeros(len(y)), fold_of=np.full(len(y), -1))
    splits = list(outer.split(X, y) if not isinstance(outer, LeaveOneOut) else outer.split(X))
    out = Parallel(n_jobs=n_jobs)(
        delayed(fixed_outer_fold)(X, y, cols, tr, te, k_grid, ranker, clf, method, n_inner, seed, fixed_k)
        for tr, te in splits)
    for f, ((tr, te), (prob, k, thr, sel, aucs)) in enumerate(zip(splits, out)):
        res.oof[te] = prob
        res.fold_of[te] = f
        res.chosen_k.append(k); res.thresholds.append(thr)
        res.selected.append(sel); res.inner_auc_by_k.append(aucs)
    return res


# ===================================================================================== classifier comparison
# Hyper-parameter grids, most regularised first: inner ties go to the first entry, so this order matters.
HP_GRIDS = {
    "RF": [None],
    "SVM": [dict(C=c, gm=g) for c in (0.1, 1, 10) for g in (0.1, 1, 10)],
    "LR": [dict(C=c) for c in (0.01, 0.1, 1, 10)],
    "KNN": [dict(n=n) for n in (11, 7, 5, 3)],
    "XGBt": [dict(d=d, lr=lr) for d in (2, 3) for lr in (0.05, 0.1, 0.3)],
}


def make_classifier(name: str, hp: dict | None, seed: int, y: np.ndarray, n_feat: int):
    """Classifier of the comparison. SVM gamma = gm / n_features; SVM / LR / k-NN on standardised features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=3, class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=hp["C"], gamma=hp["gm"] / n_feat, class_weight="balanced"))
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], class_weight="balanced", max_iter=5000))
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=hp["n"]))
    if name == "XGBt":
        from xgboost import XGBClassifier
        n1 = int((y == 1).sum()); n0 = len(y) - n1
        return XGBClassifier(n_estimators=100, max_depth=hp["d"], learning_rate=hp["lr"], importance_type="gain",
                             scale_pos_weight=n0 / n1, random_state=seed, n_jobs=1)
    raise ValueError(name)


def score(est, X) -> np.ndarray:
    """``predict_proba[:, 1]``, or ``decision_function`` for estimators without ``predict_proba`` (the SVM)."""
    return est.decision_function(X) if hasattr(est, "decision_function") and not hasattr(est, "predict_proba") \
        else est.predict_proba(X)[:, 1]


def make_model(name: str, seed: int, y: np.ndarray):
    """Model used as both ranker and classifier: ``RF`` (depth 3), ``DT`` (depth 3) or untuned ``XGB`` (depth 3)."""
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=3, class_weight="balanced",
                                      random_state=seed, n_jobs=1)
    if name == "DT":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=seed)
    if name == "XGB":
        from xgboost import XGBClassifier
        n1 = int((y == 1).sum()); n0 = len(y) - n1
        return XGBClassifier(n_estimators=100, max_depth=3, importance_type="gain",
                             scale_pos_weight=n0 / n1, random_state=seed, n_jobs=1)
    raise ValueError(name)


def rank_by_model(X, y, cols, name: str, seed: int) -> list[str]:
    """Feature names ordered by the importances of :func:`make_model` (stable argsort)."""
    imp = np.asarray(make_model(name, seed, y).fit(X, y).feature_importances_, float)
    return [cols[i] for i in np.argsort(-imp, kind="stable")]


def _model_inner_select(Xtr, ytr, cols, name, seed, k_grid, n_inner=5):
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    oof = {k: np.zeros(len(ytr)) for k in k_grid}
    col_idx = {c: i for i, c in enumerate(cols)}
    for itr, ite in skf.split(Xtr, ytr):
        order = rank_by_model(Xtr[itr], ytr[itr], cols, name, seed)
        for k in k_grid:
            idx = [col_idx[c] for c in order[:k]]
            m = make_model(name, seed, ytr[itr]).fit(Xtr[itr][:, idx], ytr[itr])
            oof[k][ite] = m.predict_proba(Xtr[ite][:, idx])[:, 1]
    aucs = {k: roc_auc_score(ytr, oof[k]) for k in k_grid}
    best = max(aucs.values())
    k_best = min(k for k in k_grid if aucs[k] >= best - TIE_TOL)  # ties -> smaller k
    return k_best, aucs, youden_threshold(ytr, oof[k_best])


def model_nested_loso(X, y, cols, name: str, seed: int, k_grid=K_GRID, folds=None) -> dict:
    """Nested LOSO with ``make_model(name)`` as ranker and classifier (serial). Used for the DT arm."""
    n = len(y)
    col_idx = {c: i for i, c in enumerate(cols)}
    oof = np.full(n, np.nan); ks, thrs, sel = [], [], []
    for te in (range(n) if folds is None else folds):
        tr = np.array([i for i in range(n) if i != te])
        k, _, thr = _model_inner_select(X[tr], y[tr], cols, name, seed, k_grid)
        order = rank_by_model(X[tr], y[tr], cols, name, seed)
        idx = [col_idx[c] for c in order[:k]]
        m = make_model(name, seed, y[tr]).fit(X[tr][:, idx], y[tr])
        oof[te] = m.predict_proba(X[[te]][:, idx])[0, 1]
        ks.append(k); thrs.append(float(thr)); sel.append(order[:k])
    return dict(oof=oof, chosen_k=ks, thresholds=thrs, selected=sel)


def classifier_outer_fold(X: np.ndarray, y: np.ndarray, cols: list[str], name: str, seed: int, te: int,
                          k_grid=K_GRID) -> tuple:
    """One LOSO fold of the classifier comparison: joint (k, hyper-parameter) inner search.

    Ranker: depth-3 RF for RF/SVM/LR/KNN, untuned XGBoost (gain) for tuned XGBoost. The grid is ordered by k, then
    by the hyper-parameter list order; ties go to the first entry. Returns ``(te, score, k, hp_index, threshold)``.
    """
    ranker = "XGB" if name == "XGBt" else "RF"
    col_idx = {c: i for i, c in enumerate(cols)}
    tr = np.array([i for i in range(len(y)) if i != te])
    Xtr, ytr = X[tr], y[tr]
    grid = [(k, h) for k in k_grid for h in range(len(HP_GRIDS[name]))]
    oof = {cfg: np.zeros(len(ytr)) for cfg in grid}
    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
        order = rank_by_model(Xtr[itr], ytr[itr], cols, ranker, seed)
        for k, h in grid:
            idx = [col_idx[c] for c in order[:k]]
            est = make_classifier(name, HP_GRIDS[name][h], seed, ytr[itr], len(idx)).fit(Xtr[itr][:, idx], ytr[itr])
            oof[(k, h)][ite] = score(est, Xtr[ite][:, idx])
    aucs = {cfg: roc_auc_score(ytr, oof[cfg]) for cfg in grid}
    best = max(aucs.values())
    k, h = next(cfg for cfg in grid if aucs[cfg] >= best - TIE_TOL)  # grid is ordered by k, then by hp list order
    thr = youden_threshold(ytr, oof[(k, h)])
    order = rank_by_model(Xtr, ytr, cols, ranker, seed)
    idx = [col_idx[c] for c in order[:k]]
    est = make_classifier(name, HP_GRIDS[name][h], seed, ytr, len(idx)).fit(Xtr[:, idx], ytr)
    return te, float(score(est, X[[te]][:, idx])[0]), k, h, float(thr)
