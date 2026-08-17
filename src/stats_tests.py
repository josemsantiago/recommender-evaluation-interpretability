"""Hypothesis tests, multiple-comparison correction, intervals, power.

Named stats_tests rather than stats so it cannot shadow the standard library.

Two rules run through this module. Every pairwise model comparison is paired,
because the models are scored on identical users. And every family of
comparisons is corrected, because twenty-eight pairwise tests at 0.05 will hand
back a significant result whether or not one exists.
"""
import numpy as np
from scipy import stats

import config as C


# ------------------------------------------------------------- paired tests
def paired_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_rel(a, b)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    return {"test": "paired t", "statistic": float(t), "p": float(p),
            "mean_diff": float(d.mean()),
            "cohen_dz": float(d.mean() / sd) if sd > 0 else 0.0,
            "n": int(n)}


def wilcoxon(a, b):
    """Non-parametric partner to the paired t, for metrics that are not normal.

    Per-user NDCG is bounded, zero-inflated and skewed, so the t-test's
    assumptions are not met and this is the test the report leads with.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"test": "wilcoxon", "statistic": 0.0, "p": 1.0,
                "median_diff": 0.0, "n_nonzero": 0}
    try:
        w, p = stats.wilcoxon(a, b, zero_method="wilcox", correction=False,
                              alternative="two-sided", mode="approx")
    except TypeError:                       # scipy renamed mode -> method
        w, p = stats.wilcoxon(a, b, zero_method="wilcox", correction=False,
                              alternative="two-sided", method="approx")
    return {"test": "wilcoxon", "statistic": float(w), "p": float(p),
            "median_diff": float(np.median(d)),
            "n_nonzero": int(np.sum(d != 0))}


def friedman(*arrays):
    """Omnibus across all models at once, before any pairwise test is read."""
    s, p = stats.friedmanchisquare(*arrays)
    return {"test": "friedman", "statistic": float(s), "p": float(p),
            "k": len(arrays), "n": len(arrays[0])}


def repeated_anova(arrays):
    """One-way repeated-measures ANOVA, the parametric omnibus.

    Reported beside Friedman so the reader can see whether the parametric and
    non-parametric omnibus agree; where they disagree the non-parametric wins,
    because the metric is not normal.
    """
    X = np.asarray(arrays, float)          # (k models, n users)
    k, n = X.shape
    gm = X.mean()
    ss_cond = n * np.sum((X.mean(axis=1) - gm) ** 2)
    ss_subj = k * np.sum((X.mean(axis=0) - gm) ** 2)
    ss_tot = np.sum((X - gm) ** 2)
    ss_err = ss_tot - ss_cond - ss_subj
    df_c, df_e = k - 1, (k - 1) * (n - 1)
    if df_e <= 0 or ss_err <= 0:
        return {"test": "rm-anova", "F": float("nan"), "p": float("nan")}
    F = (ss_cond / df_c) / (ss_err / df_e)
    p = float(stats.f.sf(F, df_c, df_e))
    return {"test": "rm-anova", "F": float(F), "p": p,
            "df_condition": int(df_c), "df_error": int(df_e),
            "partial_eta_sq": float(ss_cond / (ss_cond + ss_err))}


# ------------------------------------------------- multiple comparisons
def benjamini_hochberg(pvals, alpha=C.FDR_ALPHA):
    """Control the false discovery rate across a family of tests.

    Returned in the input order, with the adjusted p and the reject flag, so a
    table can show raw and adjusted side by side.
    """
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]     # enforce monotonicity
    adj = np.clip(adj, 0, 1)
    out_adj = np.empty(m)
    out_adj[order] = adj
    return {"p_adjusted": out_adj.tolist(),
            "reject": (out_adj <= alpha).tolist(),
            "alpha": alpha, "n_tests": int(m),
            "n_reject": int(np.sum(out_adj <= alpha))}


# ---------------------------------------------------------------- intervals
def bootstrap_ci(values, n_boot=C.BOOTSTRAP_N, alpha=0.05, seed=C.SEED, stat=np.mean):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    n = len(v)
    draws = np.array([stat(v[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"observed": float(stat(v)), "lo": float(lo), "hi": float(hi),
            "width": float(hi - lo), "n_boot": int(n_boot)}


def diff_ci(a, b, n_boot=C.BOOTSTRAP_N, alpha=0.05, seed=C.SEED):
    """Paired bootstrap of the difference, resampling users not observations."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    draws = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[k] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


# -------------------------------------------------------------------- power
def two_proportion_sample_size(p0, mde=C.AB_MDE, alpha=C.AB_ALPHA, power=C.AB_POWER):
    """Users per arm needed to detect an absolute lift of mde on a proportion."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p1 = p0 + mde
    pbar = (p0 + p1) / 2
    num = (z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (mde ** 2)))


def achieved_power_two_proportions(n_per_arm, p0, p1, alpha=C.AB_ALPHA):
    """What the test could actually detect, given the arms that materialised."""
    if n_per_arm <= 0:
        return 0.0
    se = np.sqrt(p0 * (1 - p0) / n_per_arm + p1 * (1 - p1) / n_per_arm)
    if se == 0:
        return 0.0
    z_a = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(z_a - abs(p1 - p0) / se))


# ----------------------------------------------------------- proportions
def two_proportion_test(x1, n1, x2, n2):
    """Chi-square on a 2x2 of successes and failures, with the risk difference."""
    table = np.array([[x1, n1 - x1], [x2, n2 - x2]])
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"test": "chi-square", "chi2": float(chi2), "p": float(p), "dof": int(dof),
            "p_control": float(p1), "p_treatment": float(p2),
            "abs_lift": float(p2 - p1),
            "rel_lift": float((p2 - p1) / p1) if p1 else 0.0,
            "ci_lo": float((p2 - p1) - 1.96 * se), "ci_hi": float((p2 - p1) + 1.96 * se)}
