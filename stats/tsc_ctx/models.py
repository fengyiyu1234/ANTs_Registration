"""The two tests used here, and the numbers reported with them.

  two_group    Welch t-test, 4-channel samples (5 vs 5)
  with_batch   ordinary least squares  y ~ group + batch, all 16 samples (8 vs 8)

`y` is already on its analysis scale (logit fraction, log2 density, ...), so an
effect is case minus control on that scale.
"""
from itertools import combinations, product

import numpy as np
from scipy import stats as sps


def fold_change(metric, f, mean_control, mean_case):
    """-> ratio, lo, hi as reported. Fractions: the two mean proportions divided, so the
    number matches the percentages shown; no CI (the test runs on the logit scale)."""
    if metric == "fraction":
        return mean_case / mean_control if mean_control else np.nan, np.nan, np.nan
    return 2 ** f["effect"], 2 ** f["ci_lo"], 2 ** f["ci_hi"]


def ratio_text(r):
    return f"{r.ratio:.2f}" + ("" if np.isnan(r.ratio_lo) else f" ({r.ratio_lo:.2f}-{r.ratio_hi:.2f})")


def benjamini_hochberg(p):
    """BH-adjusted p; NaN (not testable) stays NaN and is not counted."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out[order] = np.minimum(q, 1.0)
    return out


def _hedges(d, df):
    return d * (1.0 - 3.0 / (4.0 * df - 1.0))


def two_group(y, g):
    a, b = y[g == 0], y[g == 1]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    est, se = b.mean() - a.mean(), np.sqrt(va + vb)
    if se == 0:
        return None
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    dof = len(y) - 2
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / dof)
    return _summary(est, se, df, _hedges(est / sd, dof))


def _ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    s2 = resid @ resid / df
    return beta, np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X))), df, np.sqrt(s2)


def with_batch(y, g, batch):
    X = np.column_stack([np.ones(len(y)), g, batch]).astype(float)
    beta, se, df, sd = _ols(y, X)
    if se[1] == 0:
        return None
    out = _summary(beta[1], se[1], df, _hedges(beta[1] / sd, df))
    Xi = np.column_stack([X, g * batch]).astype(float)
    bi, sei, dfi, _ = _ols(y, Xi)
    out["p_group_x_batch"] = float(2 * sps.t.sf(abs(bi[3] / sei[3]), dfi)) if sei[3] > 0 else np.nan
    for value, name in ((0, "old"), (1, "new")):
        m = batch == value
        out[f"effect_{name}"] = float(y[m & (g == 1)].mean() - y[m & (g == 0)].mean())
    return out


def _summary(est, se, df, g):
    t = est / se
    half = sps.t.ppf(0.975, df) * se
    return dict(effect=float(est), se=float(se), df=float(df), t=float(t),
                p=float(2 * sps.t.sf(abs(t), df)),
                ci_lo=float(est - half), ci_hi=float(est + half), hedges_g=float(g))


def fit(y, g, batch=None):
    """-> result dict, or None if the test is undefined."""
    y, g = np.asarray(y, float), np.asarray(g, int)
    if np.isnan(y).any() or min((g == 0).sum(), (g == 1).sum()) < 2:
        return None
    if batch is None:
        return two_group(y, g)
    return with_batch(y, g, np.asarray(batch, int))


def permutation_p(y, g, batch=None):
    """Exact two-sided p: every relabelling of FF/FW that keeps the group sizes,
    within batch when there is one. Statistic = the group effect itself."""
    y, g = np.asarray(y, float), np.asarray(g, int)
    strata = [np.arange(len(y))] if batch is None else \
        [np.flatnonzero(np.asarray(batch) == v) for v in (0, 1)]
    per_stratum = []
    for idx in strata:
        k = int(g[idx].sum())
        ys, n = y[idx], len(idx)
        if k == 0 or k == n:
            return np.nan
        w = k * (n - k) / n            # weight this stratum has in the batch-adjusted effect
        per_stratum.append([(w, ys[list(c)].mean() - np.delete(ys, c).mean())
                            for c in map(list, combinations(range(n), k))])
        obs_mask = g[idx] == 1
        per_stratum[-1].insert(0, (w, ys[obs_mask].mean() - ys[~obs_mask].mean()))
    total = sum(s[0][0] for s in per_stratum)
    observed = sum(w * d for w, d in (s[0] for s in per_stratum)) / total
    values = np.array([sum(w * d for w, d in combo) / total
                       for combo in product(*(s[1:] for s in per_stratum))])
    return float((np.abs(values) >= abs(observed) - 1e-12).mean())


def leave_one_out(y, g, batch=None):
    """-> dict: effect range and largest p over dropping each sample in turn."""
    y, g = np.asarray(y, float), np.asarray(g, int)
    eff, ps = [], []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        r = fit(y[keep], g[keep], None if batch is None else np.asarray(batch)[keep])
        if r is None:
            return {}
        eff.append(r["effect"])
        ps.append(r["p"])
    full = fit(y, g, batch)["effect"]
    return dict(loo_effect_min=min(eff), loo_effect_max=max(eff), loo_p_max=max(ps),
                loo_worst=int(np.argmax(ps)),
                loo_sign_kept=bool(all(np.sign(e) == np.sign(full) for e in eff)))


def studentized_outliers(y, g, batch=None):
    """Externally studentized residual of each sample from its own group (and
    batch), and its two-sided p. Multiply p by n for a Bonferroni outlier test."""
    y, g = np.asarray(y, float), np.asarray(g, int)
    cols = [np.ones(len(y)), g] + ([] if batch is None else [batch, g * np.asarray(batch)])
    X = np.column_stack(cols).astype(float)
    XtX_inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    resid = y - X @ (XtX_inv @ X.T @ y)
    df = len(y) - X.shape[1]
    s2 = resid @ resid / df
    s2_i = (df * s2 - resid ** 2 / (1 - h)) / (df - 1)
    t = resid / np.sqrt(np.maximum(s2_i, 1e-300) * (1 - h))
    return t, 2 * sps.t.sf(np.abs(t), df - 1)
