"""Group statistics: Mann-Whitney tables with rank-biserial effect sizes, multiplicity adjustment, and the two
logistic-regression adjustments (sex/age, band power) of the Delta-Alpha group difference.

Pair "strength" = mean of the 36 ``<pair>_Mean_*`` block features of a subject; "variability" = mean of the 36
``<pair>_SD_*`` features.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .config import N_BOOT, PAIRS, SEED
from .data import aggregate


# ============================================================================================ basics
def pair_of(feature: str) -> str:
    """``Delta_Alpha_Mean_7`` -> ``Delta_Alpha``."""
    return re.match(r"^(.+?)_(Mean|SD)_(\d+)$", feature).group(1)


def pair_strength(X: pd.DataFrame, pair: str = "Delta_Alpha") -> pd.Series:
    """Subject-level coupling strength of one pair (mean of its 36 Mean blocks)."""
    return X[[c for c in X.columns if c.startswith(f"{pair}_Mean_")]].mean(axis=1)


def rank_biserial(a, h) -> float:
    """r_rb = 2*U_a/(n_a*n_h) - 1 (= Cliff's delta = 2*AUC - 1); positive = higher in group a."""
    u = mannwhitneyu(a, h).statistic
    return float(2 * u / (len(a) * len(h)) - 1)


def boot_rb_ci(a, h, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Bootstrap 95% CI of the rank-biserial correlation (each group resampled separately, group a first)."""
    rng = np.random.default_rng(seed)
    a, h = np.asarray(a), np.asarray(h)
    r = [rank_biserial(rng.choice(a, len(a)), rng.choice(h, len(h))) for _ in range(n_boot)]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)[::-1]
    adj = np.empty(m); run = 1.0
    for r, i in enumerate(o):
        rank = m - r
        run = min(run, p[i] * m / rank); adj[i] = run
    return adj


# ============================================================================================ tables
def effect_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """The 18-test table (9 pairs x strength/variability) on a subject matrix: group medians, Mann-Whitney p,
    rank-biserial r with bootstrap CI, Holm and BH across all 18 tests (rows in pair order, strength first).

    This is the table reported in the paper (``X`` = subject medians or means of the 63-subject windows).
    """
    rows = []
    for p in PAIRS:
        for summ, tag in (("strength", "_Mean_"), ("variability", "_SD_")):
            c = [col for col in X.columns if col.startswith(p + tag)]
            v = X[c].mean(axis=1)
            a, h = v[y == 1].values, v[y == 0].values
            lo, hi = boot_rb_ci(a, h)
            rows.append(dict(pair=p, summary=summ, n_blocks=len(c), ad_median=float(np.median(a)),
                             hc_median=float(np.median(h)), p=float(mannwhitneyu(a, h).pvalue),
                             r_rb=rank_biserial(a, h), r_rb_lo=lo, r_rb_hi=hi))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.values); t["p_bh"] = bh(t.p.values)
    return t


def group_summaries(df_windows: pd.DataFrame, how: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Per-subject strength (mean of 36 Mean cells) and variability (mean of 36 SD cells) per pair.

    The cohort is whatever ``df_windows`` contains: filter windows to the 63 subjects first if needed.
    """
    X, y = aggregate(df_windows, how)
    strength = pd.DataFrame({p: X[[f"{p}_Mean_{i}" for i in range(36)]].mean(axis=1) for p in PAIRS})
    variab = pd.DataFrame({p: X[[f"{p}_SD_{i}" for i in range(36)]].mean(axis=1) for p in PAIRS})
    return strength, variab, y


def group_table(df_windows: pd.DataFrame, how: str) -> pd.DataFrame:
    """Wide variant of the group table from windows (one row per pair; Bonferroni, Holm, BH over 18 tests),
    sorted by the strength p-value. Used for the linked-ear reference check."""
    s, v, y = group_summaries(df_windows, how)
    rows = []
    for p in PAIRS:
        rows.append(dict(pair=p,
                         hc_strength=s.loc[y == 0, p].median(), ad_strength=s.loc[y == 1, p].median(),
                         p_strength=mannwhitneyu(s.loc[y == 1, p], s.loc[y == 0, p]).pvalue,
                         hc_var=v.loc[y == 0, p].median(), ad_var=v.loc[y == 1, p].median(),
                         p_var=mannwhitneyu(v.loc[y == 1, p], v.loc[y == 0, p]).pvalue))
    t = pd.DataFrame(rows)
    allp = np.concatenate([t.p_strength, t.p_var])
    for name, fn in [("bonf", lambda a: np.minimum(1, a * len(a))), ("holm", holm), ("bh", bh)]:
        adj = fn(allp)
        t[f"p_strength_{name}"] = adj[:9]; t[f"p_var_{name}"] = adj[9:]
    return t.sort_values("p_strength").reset_index(drop=True)


# ============================================================================ logistic-regression adjustments
def load_participants(path) -> pd.DataFrame:
    """BIDS participants table indexed by ``participant_id`` with stripped column names."""
    demo = pd.read_csv(path, sep="\t").set_index("participant_id")
    demo.columns = [c.strip() for c in demo.columns]
    return demo


def _fit_sklearn_logit(Xd, y):
    """Unpenalised sklearn logistic regression; log-likelihood from clipped ``predict_proba``."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(penalty=None, max_iter=10000).fit(Xd, y)
    p = np.clip(m.predict_proba(Xd)[:, 1], 1e-12, 1 - 1e-12)
    return m, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), p


def _wald_se(Xd, p, j):
    """Wald SE of coefficient ``j`` (intercept excluded from ``j``) from the observed information matrix."""
    Xa = np.column_stack([np.ones(len(Xd)), Xd]); Wm = p * (1 - p)
    return float(np.sqrt(np.linalg.inv(Xa.T @ (Xa * Wm[:, None]))[j + 1, j + 1]))


def sex_age_adjustment(X: pd.DataFrame, y: pd.Series, demo: pd.DataFrame, pair: str = "Delta_Alpha") -> dict:
    """Odds ratio of AD per SD of pair strength adjusted for sex and (z-scored) age, with the likelihood-ratio
    test against the sex + age model; plus within-group sex differences, a sex + age-only LOSO AUC and Fisher's test.

    z-scores use ddof=1. ``demo`` is :func:`load_participants` output (columns ``Gender``, ``Age``).
    """
    from scipy.stats import chi2, fisher_exact
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneOut
    d = demo.loc[X.index]
    da = pair_strength(X, pair)
    z = lambda v: (v - v.mean()) / v.std(ddof=1)  # noqa: E731
    sex = (d["Gender"].str.strip() == "M").astype(float).values
    age = z(d["Age"].astype(float)).values
    yv = y.values
    full = np.column_stack([z(da).values, sex, age]); red = np.column_stack([sex, age])
    mf, llf, pf = _fit_sklearn_logit(full, yv); _, llr, _ = _fit_sklearn_logit(red, yv)
    lr = 2 * (llf - llr); b = float(mf.coef_[0][0]); se = _wald_se(full, pf, 0)
    mu, _, _ = _fit_sklearn_logit(z(da).values[:, None], yv)
    within = {}
    for g, lab in ((1, "AD"), (0, "HC")):
        msk = yv == g
        a, h = da.values[msk & (sex == 1)], da.values[msk & (sex == 0)]
        within[lab] = dict(n_m=len(a), n_f=len(h), p=float(mannwhitneyu(a, h).pvalue), r_rb_m_vs_f=rank_biserial(a, h))
    oof = np.zeros(len(yv))
    for tr, te in LeaveOneOut().split(red):
        oof[te] = LogisticRegression(penalty=None, max_iter=10000).fit(red[tr], yv[tr]).predict_proba(red[te])[:, 1]
    tab = [[int(((yv == 1) & (sex == 1)).sum()), int(((yv == 1) & (sex == 0)).sum())],
           [int(((yv == 0) & (sex == 1)).sum()), int(((yv == 0) & (sex == 0)).sum())]]
    return dict(adjusted=dict(or_per_sd=float(np.exp(b)), ci=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
                              lr_stat=float(lr), p=float(chi2.sf(lr, 1))),
                unadjusted_or_per_sd=float(np.exp(mu.coef_[0][0])), sex_coef_or=float(np.exp(mf.coef_[0][1])),
                within_group_sex=within, sex_age_only_loso_auc=float(roc_auc_score(np.asarray(yv), oof)),
                sex_table_AD_HC_x_M_F=tab, fisher_p=float(fisher_exact(tab).pvalue))


def _logit_manual(X, yv):
    """Unpenalised sklearn fit; log-likelihood from the explicit sigmoid and the inverse information matrix."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(penalty=None, max_iter=10000).fit(X, yv)
    Xc = np.column_stack([np.ones(len(X)), X]); b = np.concatenate([m.intercept_, m.coef_[0]])
    p = 1 / (1 + np.exp(-Xc @ b))
    return float(np.sum(yv * np.log(p) + (1 - yv) * np.log(1 - p))), b, np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None]))


def power_adjustment(X: pd.DataFrame, y: pd.Series, band_power: pd.DataFrame, pair: str = "Delta_Alpha",
                     phase_band: str = "Delta", amp_band: str = "Alpha") -> dict:
    """Odds ratio of AD per SD of pair strength adjusted for phase-band and amplitude-band relative power, with the
    likelihood-ratio test against the power-only model. z-scores use ddof=0.

    ``band_power`` is the subject x band table of :func:`gpac.band_power.subject_band_power`.
    """
    from scipy.stats import chi2
    z = lambda v: (v - v.mean()) / v.std(ddof=0)  # noqa: E731
    g = pair_strength(X, pair).values
    ph, am, yv = band_power.loc[X.index, phase_band].values, band_power.loc[X.index, amp_band].values, y.values
    l0, _, _ = _logit_manual(np.column_stack([z(ph), z(am)]), yv)
    l1, b, cov = _logit_manual(np.column_stack([z(g), z(ph), z(am)]), yv)
    se = np.sqrt(cov[1, 1])
    return dict(n=len(yv), or_per_sd=float(np.exp(b[1])), or_ci=[float(np.exp(b[1] - 1.96 * se)), float(np.exp(b[1] + 1.96 * se))],
                lr_p=float(chi2.sf(2 * (l1 - l0), 1)))


def strength_test(X: pd.DataFrame, y: pd.Series, pair: str = "Delta_Alpha") -> dict:
    """Mann-Whitney test of one pair's strength with rank-biserial r and bootstrap CI (AD vs HC)."""
    s = pair_strength(X, pair)
    a, h = s[y == 1].values, s[y == 0].values
    return dict(n=len(y), p=float(mannwhitneyu(a, h).pvalue), r_rb=rank_biserial(a, h), r_ci=list(boot_rb_ci(a, h)))
