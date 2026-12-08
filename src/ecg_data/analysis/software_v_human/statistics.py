"""EHJ-DH statistical helpers: CIs, comparisons, HAC trends, reliability, and formatting.

Analysis methods used in this study:
- Two-sided tests at alpha = 0.05.
- 95% Wilson score CIs for proportions; Newcombe-Wilson CIs for rate differences.
- Volume-weighted Newey-West (HAC) WLS for quarterly trends, with equal-weight OLS sensitivity estimates.
- Fleiss' kappa, Cohen's kappa, Gwet's AC1 (stratified bootstrap 95% CIs), exact McNemar /
  Stuart-Maxwell bias tests, and post-stratified weighting for stratified samples.
"""

from collections import Counter
import math
import platform

import numpy as np
from scipy import stats

ALPHA = 0.05
CATEGORIES = ("preferential", "factual", "uncertain")
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 0


def software_versions():
    """Return runtime versions for EHJ Statistical Analysis reporting."""
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("scipy", "pandas", "matplotlib", "sklearn"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            pass
    return versions


def format_pct(k, n):
    """Format a count ratio per EHJ rules: integer if n < 200, 1 decimal if n >= 200."""
    if not n:
        return "N/A"
    rate = k / n
    if n < 200:
        return f"{100 * rate:.0f}%"
    if 0 < rate < 0.001:
        return "<0.1%"
    if 0.999 < rate < 1:
        return ">99.9%"
    return f"{100 * rate:.1f}%"


def format_rate(rate, n=None):
    """Format a proportion in [0, 1] as an EHJ-compliant percentage string."""
    if rate is None or math.isnan(rate):
        return "N/A"
    if n is not None and n < 200:
        return f"{100 * rate:.0f}%"
    if 0 < rate < 0.001:
        return "<0.1%"
    if 0.999 < rate < 1:
        return ">99.9%"
    return f"{100 * rate:.1f}%"


def format_p(p_value):
    """Format a two-sided P-value per EHJ guidelines (P < 0.0001 floor)."""
    if p_value is None or math.isnan(p_value):
        return "P = N/A"
    if p_value < 0.0001:
        return "P < 0.0001"
    if p_value < 0.001 or 0.0495 <= p_value < 0.05:
        return f"P = {p_value:.4f}"
    if p_value < 0.01 or 0.045 <= p_value < 0.055:
        return f"P = {p_value:.3f}"
    if p_value > 0.99:
        return "P > 0.99"
    return f"P = {p_value:.2f}"


def wilson_ci(k, n, alpha=ALPHA):
    """Wilson score confidence interval for a binomial proportion k / n."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return {"k": k, "n": n, "rate": None, "ci_low": None, "ci_high": None}
    if not 0 <= k <= n:
        raise ValueError(f"Expected 0 <= k <= n, got k={k}, n={n}.")

    p = k / n
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return {
        "k": k,
        "n": n,
        "rate": p,
        "ci_low": 0.0 if k == 0 else max(0.0, center - half),
        "ci_high": 1.0 if k == n else min(1.0, center + half),
    }


def patient_cluster_summary(patient_counts):
    """ECG-weighted proportions and patient-cluster sandwich intervals in linked pairs."""
    counts = np.asarray(list(patient_counts), dtype=np.int64).reshape(-1, 2 + len(CATEGORIES))
    total = counts.sum(axis=1)
    classified = counts[:, 2:].sum(axis=1)

    def proportion(events, denominators):
        eligible = denominators > 0
        patients = int(eligible.sum())
        n, k = int(denominators.sum()), int(events.sum())
        rate = k / n if n else None
        result = dict(patients=patients, n=n, k=k, rate=rate, ci_low=None, ci_high=None)
        if patients >= 2 and 0 < k < n:
            residual = events[eligible] - rate * denominators[eligible]
            se = np.linalg.norm(residual) / n * math.sqrt(patients / (patients - 1))
            margin = stats.t.ppf(1 - ALPHA / 2, patients - 1) * se
            result.update(ci_low=max(0., rate - margin), ci_high=min(1., rate + margin))
        return result

    positive_totals = total[total > 0]
    if len(positive_totals):
        q1, median, q3 = (float(v) for v in np.percentile(positive_totals, [25, 50, 75]))
        ecgs_per_patient = {"median": median, "q1": q1, "q3": q3}
    else:
        ecgs_per_patient = {"median": None, "q1": None, "q3": None}

    return {
        "ecgs_per_patient": ecgs_per_patient,
        "edit_rate": proportion(total - counts[:, 0], total),
        "llm_categories": {cat: proportion(counts[:, i], classified) for i, cat in enumerate(CATEGORIES, 2)},
    }


def compare_proportions(k1, n1, k2, n2, alpha=ALPHA):
    """Compare two independent proportions with Newcombe-Wilson CI, RR, and two-sided test."""
    w1 = wilson_ci(k1, n1, alpha=alpha)
    w2 = wilson_ci(k2, n2, alpha=alpha)
    if w1["rate"] is None or w2["rate"] is None:
        return {
            "group1": w1, "group2": w2,
            "diff": None, "diff_ci_low": None, "diff_ci_high": None,
            "diff_pp": None, "diff_pp_ci_low": None, "diff_pp_ci_high": None,
            "risk_ratio": None, "rr_ci_low": None, "rr_ci_high": None,
            "test": None, "statistic": None, "p_value": None,
        }

    p1, l1, u1 = w1["rate"], w1["ci_low"], w1["ci_high"]
    p2, l2, u2 = w2["rate"], w2["ci_low"], w2["ci_high"]

    # Newcombe (1998) Method 10 hybrid score interval for p1 - p2.
    diff = p1 - p2
    delta_low = math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    delta_high = math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    diff_low = max(-1.0, diff - delta_low)
    diff_high = min(1.0, diff + delta_high)

    # Katz log-normal 95% CI for relative risk when both numerators are positive.
    rr = rr_low = rr_high = None
    if k1 > 0 and k2 > 0:
        rr = p1 / p2
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        se_log = math.sqrt((1.0 - p1) / k1 + (1.0 - p2) / k2)
        rr_low = math.exp(math.log(rr) - z * se_log)
        rr_high = math.exp(math.log(rr) + z * se_log)

    table = np.array([[k1, n1 - k1], [k2, n2 - k2]], dtype=float)
    col_sums = table.sum(axis=0)
    if np.any(col_sums == 0):
        test_name, stat, p_val = "degenerate", 0.0, 1.0
    else:
        chi2, p_chi2, _, expected = stats.chi2_contingency(table, correction=False)
        if np.any(expected < 5):
            _, p_val = stats.fisher_exact(table.astype(int), alternative="two-sided")
            test_name, stat, p_val = "fisher_exact", None, float(p_val)
        else:
            test_name, stat, p_val = "pearson_chi2", float(chi2), float(p_chi2)

    return {
        "group1": w1,
        "group2": w2,
        "diff": diff,
        "diff_ci_low": diff_low,
        "diff_ci_high": diff_high,
        "diff_pp": 100.0 * diff,
        "diff_pp_ci_low": 100.0 * diff_low,
        "diff_pp_ci_high": 100.0 * diff_high,
        "risk_ratio": rr,
        "rr_ci_low": rr_low,
        "rr_ci_high": rr_high,
        "test": test_name,
        "statistic": stat,
        "p_value": p_val,
    }


def compare_distributions(table_rows):
    """Pearson chi-square homogeneity test with Cramer's V on an R x C count table."""
    table = np.asarray(table_rows, dtype=float)
    row_mask = table.sum(axis=1) > 0
    col_mask = table.sum(axis=0) > 0
    reduced = table[np.ix_(row_mask, col_mask)]
    n_total = float(reduced.sum())
    if reduced.shape[0] < 2 or reduced.shape[1] < 2 or n_total <= 0:
        return {"chi2": None, "dof": 0, "p_value": None, "cramers_v": None, "n": int(n_total)}

    chi2, p_val, dof, _ = stats.chi2_contingency(reduced, correction=False)
    min_dim = min(reduced.shape) - 1
    cramers_v = math.sqrt(chi2 / (n_total * min_dim)) if min_dim > 0 else 0.0
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "cramers_v": float(cramers_v),
        "n": int(n_total),
    }


def _finite_float(value):
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _durbin_watson(residuals):
    if len(residuals) < 2:
        return None
    denom = float(np.dot(residuals, residuals))
    if denom <= 0:
        return None
    diff = np.diff(residuals)
    return float(np.dot(diff, diff) / denom)


def _wls_hac_components(x, y, weights, quarters):
    """Fit WLS regression and finite-sample Newey-West (Bartlett HAC) covariance matrix.

    Uses the Newey-West (1994) automatic lag bandwidth L = floor(4 * (T / 100)^(2/9))
    and finite-sample degrees-of-freedom scaling T / (T - 2).
    """
    n_obs = len(x)
    if n_obs < 2:
        return None
    w = np.asarray(weights, dtype=float)
    if np.any(w <= 0) or np.ptp(x) == 0:
        return None
    w = w / float(np.mean(w))

    X = np.column_stack([np.ones(n_obs), x])
    Xw = X * w[:, None]
    try:
        XtWX_inv = np.linalg.inv(Xw.T @ X)
    except np.linalg.LinAlgError:
        return None

    beta = XtWX_inv @ (Xw.T @ y)
    residuals = y - X @ beta
    if n_obs < 3 or np.ptp(y) == 0:
        return beta, None, 0, residuals

    # Scores s_t = X_t * w_t * e_t; sandwich V = (X'WX)^-1 S (X'WX)^-1.
    scores = Xw * residuals[:, None]
    max_lag = min(n_obs - 2, max(1, int(math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))))
    meat = scores.T @ scores
    calendar_scores = np.zeros((quarters[-1] - quarters[0] + 1, scores.shape[1]))
    calendar_scores[quarters - quarters[0]] = scores
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = calendar_scores[lag:].T @ calendar_scores[:-lag]
        meat = meat + weight * (gamma + gamma.T)

    cov = (n_obs / (n_obs - 2.0)) * (XtWX_inv @ meat @ XtWX_inv)
    return beta, cov, int(max_lag), residuals


def _newey_west_wls(x, y, weights, quarters, alpha=ALPHA):
    """Weighted least squares with Newey-West (Bartlett HAC) standard errors."""
    components = _wls_hac_components(x, y, weights, quarters)
    if components is None:
        return None
    beta, cov, max_lag, residuals = components
    n_obs = len(x)
    fit = {
        "bins": int(n_obs),
        "slope_pp_per_year": float(beta[1]),
        "intercept": float(beta[0]),
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "p_value": None,
        "hac_lag": 0,
        "durbin_watson": _durbin_watson(residuals),
    }
    if cov is None or float(cov[1, 1]) <= 0:
        return fit

    se = math.sqrt(float(cov[1, 1]))
    df = n_obs - 2
    t_stat = float(beta[1]) / se
    margin = float(stats.t.ppf(1.0 - alpha / 2.0, df)) * se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    fit.update(
        se=se,
        ci_low=float(beta[1] - margin),
        ci_high=float(beta[1] + margin),
        p_value=p_val,
        hac_lag=max_lag,
    )
    return fit


def fit_quarterly_trend(bins, *, rate_key="rate", n_key="n", alpha=ALPHA, days_per_year=365.25):
    """Fit equal-weight OLS and volume-weighted Newey-West HAC-WLS to quarterly rates."""
    eligible = sorted(
        (row for row in bins if row["used"] and row.get(rate_key) is not None),
        key=lambda row: row["quarter"],
    )
    if len(eligible) < 2:
        return None

    # Parse ISO dates without requiring pandas inside the core statistics helper.
    timestamps = np.array([np.datetime64(row["quarter"][:10], "D") for row in eligible])
    x = (timestamps - timestamps[0]).astype("timedelta64[D]").astype(float) / days_per_year
    y = np.array([100.0 * float(row[rate_key]) for row in eligible], dtype=float)
    weights = np.array([float(row[n_key]) for row in eligible], dtype=float)

    result = stats.linregress(x, y)
    residuals = y - (result.intercept + result.slope * x)
    ols = {
        "bins": int(len(eligible)),
        "total_n": int(weights.sum()),
        "origin": eligible[0]["quarter"],
        "end": eligible[-1]["quarter"],
        "slope_pp_per_year": _finite_float(result.slope),
        "intercept": _finite_float(result.intercept),
        "se": _finite_float(result.stderr) if len(eligible) >= 3 and np.ptp(y) > 0 else None,
        "r_squared": _finite_float(result.rvalue ** 2),
        "ci_low": None,
        "ci_high": None,
        "p_value": None,
        "durbin_watson": _finite_float(_durbin_watson(residuals)),
    }
    if len(eligible) >= 3 and np.ptp(y) > 0 and ols["se"] is not None:
        margin = float(stats.t.ppf(1.0 - alpha / 2.0, len(eligible) - 2)) * ols["se"]
        ols.update(
            ci_low=_finite_float(result.slope - margin),
            ci_high=_finite_float(result.slope + margin),
            p_value=_finite_float(result.pvalue),
        )

    quarters = timestamps.astype("datetime64[M]").astype(int) // 3
    wls_hac = _newey_west_wls(x, y, weights, quarters, alpha=alpha)
    return {**ols, "wls_hac": wls_hac}


def wls_hac_confidence_band(x_grid, x_obs, y_obs, weights, quarters, alpha=ALPHA):
    """Pointwise 95% Newey-West HAC confidence band around the WLS regression line."""
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    quarters = np.asarray(quarters, dtype=int)
    components = _wls_hac_components(x_obs, y_obs, weights, quarters)
    if components is None or components[1] is None:
        return None

    beta, cov, _, _ = components
    y_pred = beta[0] + beta[1] * x_grid
    var_pred = cov[0, 0] + 2.0 * cov[0, 1] * x_grid + cov[1, 1] * (x_grid ** 2)
    if np.any(var_pred < 0):
        return None
    half = float(stats.t.ppf(1.0 - alpha / 2.0, len(x_obs) - 2)) * np.sqrt(var_pred)
    return y_pred, y_pred - half, y_pred + half


def ols_confidence_band(x_grid, x_obs, y_obs, alpha=ALPHA):
    """Pointwise 95% confidence band around the OLS mean regression line."""
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    n_obs = len(x_obs)
    if n_obs < 3 or np.ptp(x_obs) == 0:
        return None

    result = stats.linregress(x_obs, y_obs)
    y_hat_obs = result.intercept + result.slope * x_obs
    s_err = math.sqrt(float(np.sum((y_obs - y_hat_obs) ** 2)) / (n_obs - 2))
    x_mean = float(np.mean(x_obs))
    s_xx = float(np.sum((x_obs - x_mean) ** 2))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n_obs - 2))

    y_pred = result.intercept + result.slope * x_grid
    se_mean = s_err * np.sqrt(1.0 / n_obs + ((x_grid - x_mean) ** 2) / s_xx)
    half = t_crit * se_mean
    return y_pred, y_pred - half, y_pred + half


def _bootstrap_ci(n_items, statistic_fn, *, strata=None, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, alpha=ALPHA):
    """Nonparametric percentile bootstrap CI over subject indices."""
    if n_items < 2 or n_boot <= 0:
        return None, None
    rng = np.random.default_rng(seed)
    groups = {}
    if strata is not None:
        if len(strata) != n_items:
            raise ValueError("Each bootstrap item needs a stratum.")
        for i, stratum in enumerate(strata):
            groups.setdefault(stratum, []).append(i)
    estimates = []
    for _ in range(n_boot):
        if groups:
            indices = np.concatenate([rng.choice(g, size=len(g)) for g in groups.values()])
        else:
            indices = rng.integers(0, n_items, size=n_items)
        value = statistic_fn(indices)
        if value is not None and not math.isnan(value):
            estimates.append(value)
    if len(estimates) < max(20, n_boot // 10):
        return None, None
    low, high = np.percentile(estimates, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high)


def _cohen_kappa_point(y1, y2, labels):
    n = len(y1)
    if n == 0:
        return None
    label_to_idx = {label: i for i, label in enumerate(labels)}
    q = len(labels)
    cm = np.zeros((q, q), dtype=float)
    for a, b in zip(y1, y2):
        cm[label_to_idx[a], label_to_idx[b]] += 1.0
    p_o = float(np.trace(cm)) / n
    p_e = float(np.dot(cm.sum(axis=1), cm.sum(axis=0))) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def _fleiss_kappa_point(rows, labels):
    n = len(rows)
    if n == 0:
        return None
    m = len(rows[0])
    if m < 2:
        return None
    label_to_idx = {label: i for i, label in enumerate(labels)}
    q = len(labels)
    counts = np.zeros((n, q), dtype=float)
    for i, row in enumerate(rows):
        for label in row:
            counts[i, label_to_idx[label]] += 1.0
    p_i = (np.sum(counts * counts, axis=1) - m) / (m * (m - 1.0))
    p_o = float(np.mean(p_i))
    pi_k = np.sum(counts, axis=0) / (n * m)
    p_e = float(np.sum(pi_k * pi_k))
    if abs(1.0 - p_e) < 1e-12:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def _gwet_ac1_point(rows, labels):
    n = len(rows)
    if n == 0:
        return None
    m = len(rows[0])
    q = len(labels)
    if m < 2 or q < 2:
        return None
    label_to_idx = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((n, q), dtype=float)
    for i, row in enumerate(rows):
        for label in row:
            counts[i, label_to_idx[label]] += 1.0
    p_i = (np.sum(counts * counts, axis=1) - m) / (m * (m - 1.0))
    p_o = float(np.mean(p_i))
    pi_k = np.sum(counts, axis=0) / (n * m)
    p_e = float(np.sum(pi_k * (1.0 - pi_k))) / (q - 1.0)
    if abs(1.0 - p_e) < 1e-12:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def pairwise_agreement(y1, y2, *, labels=CATEGORIES, strata=None, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, alpha=ALPHA):
    """Exact agreement (Wilson CI), Cohen's kappa, and Gwet's AC1 (bootstrap 95% CIs)."""
    pairs = [(a, b) for a, b in zip(y1, y2) if a is not None and b is not None]
    if strata is not None:
        strata = [s for a, b, s in zip(y1, y2, strata, strict=True) if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "exact_agreement": wilson_ci(0, 0, alpha=alpha),
            "cohen_kappa": {"estimate": None, "ci_low": None, "ci_high": None},
            "gwet_ac1": {"estimate": None, "ci_low": None, "ci_high": None},
        }

    a_arr = [a for a, _ in pairs]
    b_arr = [b for _, b in pairs]
    exact = wilson_ci(sum(a == b for a, b in pairs), n, alpha=alpha)
    kappa = _cohen_kappa_point(a_arr, b_arr, labels)
    ac1 = _gwet_ac1_point(pairs, labels)
    k_lo, k_hi = _bootstrap_ci(
        n, lambda idx: _cohen_kappa_point([a_arr[i] for i in idx], [b_arr[i] for i in idx], labels),
        strata=strata, n_boot=n_boot, seed=seed, alpha=alpha,
    )
    a_lo, a_hi = _bootstrap_ci(
        n, lambda idx: _gwet_ac1_point([pairs[i] for i in idx], labels),
        strata=strata, n_boot=n_boot, seed=seed + 1, alpha=alpha,
    )
    return {
        "n": n,
        "exact_agreement": exact,
        "cohen_kappa": {"estimate": kappa, "ci_low": k_lo, "ci_high": k_hi},
        "gwet_ac1": {"estimate": ac1, "ci_low": a_lo, "ci_high": a_hi},
    }


def multi_rater_agreement(rows, *, labels=CATEGORIES, strata=None, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, alpha=ALPHA):
    """Unanimous exact agreement, Fleiss' kappa, and Gwet's AC1 for m >= 2 raters."""
    complete = [tuple(row) for row in rows if all(val is not None for val in row)]
    if strata is not None:
        strata = [s for row, s in zip(rows, strata, strict=True) if all(v is not None for v in row)]
    n = len(complete)
    if n == 0 or len(complete[0]) < 2:
        return {
            "n": n,
            "n_raters": len(complete[0]) if complete else 0,
            "unanimous_agreement": wilson_ci(0, 0, alpha=alpha),
            "fleiss_kappa": {"estimate": None, "ci_low": None, "ci_high": None},
            "gwet_ac1": {"estimate": None, "ci_low": None, "ci_high": None},
        }

    unanimous = wilson_ci(sum(len(set(row)) == 1 for row in complete), n, alpha=alpha)
    fleiss = _fleiss_kappa_point(complete, labels)
    ac1 = _gwet_ac1_point(complete, labels)
    f_lo, f_hi = _bootstrap_ci(
        n, lambda idx: _fleiss_kappa_point([complete[i] for i in idx], labels),
        strata=strata, n_boot=n_boot, seed=seed, alpha=alpha,
    )
    a_lo, a_hi = _bootstrap_ci(
        n, lambda idx: _gwet_ac1_point([complete[i] for i in idx], labels),
        strata=strata, n_boot=n_boot, seed=seed + 1, alpha=alpha,
    )
    return {
        "n": n,
        "n_raters": len(complete[0]),
        "unanimous_agreement": unanimous,
        "fleiss_kappa": {"estimate": fleiss, "ci_low": f_lo, "ci_high": f_hi},
        "gwet_ac1": {"estimate": ac1, "ci_low": a_lo, "ci_high": a_hi},
    }


def majority_consensus(labels_row):
    """Return strict majority label among non-null raters, or None if no majority exists."""
    valid = [label for label in labels_row if label is not None]
    if not valid:
        return None
    top_label, top_count = Counter(valid).most_common(1)[0]
    if top_count > len(valid) / 2:
        return top_label
    return None


def mcnemar_exact(y_true, y_pred, positive="factual"):
    """Exact two-sided binomial McNemar test for paired directional bias."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and p is not None]
    n = len(pairs)
    tp = sum(t == positive and p == positive for t, p in pairs)
    tn = sum(t != positive and p != positive for t, p in pairs)
    # fp: pred positive, true negative (LLM over-calls factual); fn: pred negative, true positive.
    fp = sum(t != positive and p == positive for t, p in pairs)
    fn = sum(t == positive and p != positive for t, p in pairs)
    discordant = fp + fn
    p_val = float(stats.binomtest(min(fp, fn), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    return {
        "n": n,
        "positive": positive,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "discordant": discordant,
        "pred_rate": (tp + fp) / n if n else None,
        "true_rate": (tp + fn) / n if n else None,
        "diff_pp": 100.0 * (fp - fn) / n if n else None,
        "discordant_odds_ratio": (fp / fn) if fn > 0 else None,
        "p_value": p_val,
    }


def stuart_maxwell_test(confusion_matrix):
    """Stuart-Maxwell test of marginal homogeneity for a K x K paired contingency table."""
    cm = np.asarray(confusion_matrix, dtype=float)
    k = cm.shape[0]
    if cm.shape != (k, k) or k < 2:
        return {"statistic": None, "dof": 0, "p_value": None}

    # Drop categories with no discordant observations, then omit one redundant category.
    diag = np.array([cm[i, :].sum() + cm[:, i].sum() - 2.0 * cm[i, i] for i in range(k)])
    active = np.flatnonzero(diag > 0)
    if len(active) < 2:
        return {"statistic": 0.0, "dof": 0, "p_value": 1.0}

    keep = active[:-1]
    d = cm.sum(axis=1) - cm.sum(axis=0)
    d_red = d[keep]
    m = len(keep)
    S_red = np.zeros((m, m), dtype=float)
    for a, i in enumerate(keep):
        S_red[a, a] = diag[i]
        for b in range(a + 1, m):
            j = keep[b]
            S_red[a, b] = -(cm[i, j] + cm[j, i])
            S_red[b, a] = S_red[a, b]

    if np.linalg.matrix_rank(S_red) < m:
        return {"statistic": None, "dof": 0, "p_value": None}

    stat = float(d_red.T @ np.linalg.solve(S_red, d_red))
    dof = int(m)
    p_val = float(stats.chi2.sf(stat, dof))
    return {"statistic": stat, "dof": dof, "p_value": p_val}


def binary_classification_metrics(y_true, y_pred, *, positive="factual", strata=None, alpha=ALPHA,
                                  n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED):
    """Binary sensitivity, specificity, PPV, NPV, accuracy, and F1 with 95% CIs."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and p is not None]
    if strata is not None:
        strata = [s for t, p, s in zip(y_true, y_pred, strata, strict=True) if t is not None and p is not None]
    tp = sum(t == positive and p == positive for t, p in pairs)
    fp = sum(t != positive and p == positive for t, p in pairs)
    fn = sum(t == positive and p != positive for t, p in pairs)
    tn = sum(t != positive and p != positive for t, p in pairs)
    n = len(pairs)

    def f1_from_counts(t_p, f_p, f_n):
        denom = 2 * t_p + f_p + f_n
        return (2.0 * t_p / denom) if denom else None

    f1 = f1_from_counts(tp, fp, fn)

    def f1_boot(idx):
        sub_tp = sum(pairs[i][0] == positive and pairs[i][1] == positive for i in idx)
        sub_fp = sum(pairs[i][0] != positive and pairs[i][1] == positive for i in idx)
        sub_fn = sum(pairs[i][0] == positive and pairs[i][1] != positive for i in idx)
        return f1_from_counts(sub_tp, sub_fp, sub_fn)

    f1_lo, f1_hi = _bootstrap_ci(n, f1_boot, strata=strata, n_boot=n_boot, seed=seed, alpha=alpha)
    return {
        "n": n,
        "positive": positive,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": wilson_ci(tp + tn, n, alpha=alpha),
        "sensitivity": wilson_ci(tp, tp + fn, alpha=alpha),
        "specificity": wilson_ci(tn, tn + fp, alpha=alpha),
        "ppv": wilson_ci(tp, tp + fp, alpha=alpha),
        "npv": wilson_ci(tn, tn + fn, alpha=alpha),
        "f1": {"estimate": f1, "ci_low": f1_lo, "ci_high": f1_hi},
        "mcnemar": mcnemar_exact(y_true, y_pred, positive=positive),
    }


def post_stratified_validation(records, stratum_weights, *, llm_key="model_category",
                               human_key="consensus", strata=("preferential", "factual"),
                               labels=CATEGORIES, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                               alpha=ALPHA):
    """Weight stratified validation pairs back to full-dataset LLM stratum proportions.

    stratum_weights maps each LLM stratum (preferential, factual) to its full-dataset
    count or proportion among classified preferential/factual edited pairs.
    """
    valid_weights = {s: float(stratum_weights.get(s, 0.0)) for s in strata}
    total_weight = sum(valid_weights.values())
    if total_weight <= 0:
        return None
    weights = {s: valid_weights[s] / total_weight for s in strata}

    grouped = {
        s: [r[human_key] for r in records if r.get(llm_key) == s and r.get(human_key) is not None]
        for s in strata
    }
    if any(len(grouped[s]) == 0 for s in strata):
        return None

    def compute(sample_by_stratum):
        # Joint distribution P(LLM=s, Human=c) = w_s * P(Human=c | LLM=s).
        joint = {s: {c: 0.0 for c in labels} for s in strata}
        for s in strata:
            vals = sample_by_stratum[s]
            n_s = len(vals)
            for c in labels:
                joint[s][c] = weights[s] * (sum(v == c for v in vals) / n_s)

        exact_agree = sum(joint[s][s] for s in strata)
        human_prev = {c: sum(joint[s][c] for s in strata) for c in labels}

        # Population-weighted binary metrics treating factual as positive.
        tp = joint["factual"]["factual"]
        fp = sum(joint["factual"][c] for c in labels if c != "factual")
        fn = joint["preferential"]["factual"]
        tn = sum(joint["preferential"][c] for c in labels if c != "factual")
        sens = tp / (tp + fn) if (tp + fn) > 0 else None
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
        ppv = tp / (tp + fp) if (tp + fp) > 0 else None
        npv = tn / (tn + fn) if (tn + fn) > 0 else None

        # Population-weighted Cohen's kappa across all categories.
        p_e = sum(weights[s] * human_prev[s] for s in strata)
        kappa = (exact_agree - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-12 else None
        return {
            "exact_agreement": exact_agree,
            "cohen_kappa": kappa,
            "adjusted_prevalence": human_prev,
            "factual_sensitivity": sens,
            "factual_specificity": spec,
            "factual_ppv": ppv,
            "factual_npv": npv,
        }

    point = compute(grouped)
    rng = np.random.default_rng(seed)
    boot_values = {
        "exact_agreement": [], "cohen_kappa": [],
        "factual_sensitivity": [], "factual_specificity": [],
        "factual_ppv": [], "factual_npv": [],
        **{f"prev_{c}": [] for c in labels},
    }
    for _ in range(n_boot):
        resampled = {
            s: [grouped[s][i] for i in rng.integers(0, len(grouped[s]), size=len(grouped[s]))]
            for s in strata
        }
        est = compute(resampled)
        for key in ("exact_agreement", "cohen_kappa", "factual_sensitivity",
                    "factual_specificity", "factual_ppv", "factual_npv"):
            if est[key] is not None and not math.isnan(est[key]):
                boot_values[key].append(est[key])
        for c in labels:
            boot_values[f"prev_{c}"].append(est["adjusted_prevalence"][c])

    def pack(value, samples):
        if value is None or len(samples) < max(20, n_boot // 10):
            return {"estimate": value, "ci_low": None, "ci_high": None}
        lo, hi = np.percentile(samples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return {"estimate": float(value), "ci_low": float(lo), "ci_high": float(hi)}

    return {
        "stratum_weights": weights,
        "stratum_sample_sizes": {s: len(grouped[s]) for s in strata},
        "exact_agreement": pack(point["exact_agreement"], boot_values["exact_agreement"]),
        "cohen_kappa": pack(point["cohen_kappa"], boot_values["cohen_kappa"]),
        "adjusted_prevalence": {
            c: pack(point["adjusted_prevalence"][c], boot_values[f"prev_{c}"])
            for c in labels
        },
        "factual_sensitivity": pack(point["factual_sensitivity"], boot_values["factual_sensitivity"]),
        "factual_specificity": pack(point["factual_specificity"], boot_values["factual_specificity"]),
        "factual_ppv": pack(point["factual_ppv"], boot_values["factual_ppv"]),
        "factual_npv": pack(point["factual_npv"], boot_values["factual_npv"]),
    }
