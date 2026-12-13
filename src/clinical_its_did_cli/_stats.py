"""Estimation helpers shared by the ITS, CITS and DiD engines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from . import _linalg as la
from ._distributions import chi2_sf, f_sf, t_quantile, t_two_sided


@dataclass
class Fit:
    names: List[str]
    beta: List[float]
    vcov: List[List[float]]
    resid: List[float]
    fitted: List[float]
    rss: float
    n: int
    k: int
    df_resid: int

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(name) from None

    def coef(self, name: str) -> float:
        return self.beta[self.index(name)]

    def se(self, name: str) -> float:
        i = self.index(name)
        return math.sqrt(max(self.vcov[i][i], 0.0))

    @property
    def sigma(self) -> float:
        return math.sqrt(self.rss / self.df_resid) if self.df_resid > 0 else float("nan")

    def coefficient_rows(self, level: float = 0.95) -> List[dict]:
        crit = t_quantile(1.0 - (1.0 - level) / 2.0, self.df_resid)
        rows: List[dict] = []
        for i, name in enumerate(self.names):
            est = self.beta[i]
            se = math.sqrt(max(self.vcov[i][i], 0.0))
            if se > 0.0 and math.isfinite(se):
                tstat = est / se
                pval = t_two_sided(tstat, self.df_resid)
            else:
                tstat = float("nan")
                pval = float("nan")
            rows.append(
                {
                    "term": name,
                    "estimate": est,
                    "std_error": se,
                    "t_value": tstat,
                    "p_value": pval,
                    "ci_low": est - crit * se,
                    "ci_high": est + crit * se,
                }
            )
        return rows

    def linear_combination(self, weights: Sequence[float]) -> dict:
        """Estimate w'beta with delta-method SE and t-based inference."""
        if len(weights) != len(self.beta):
            raise ValueError("weight vector has the wrong length")
        est = sum(w * b for w, b in zip(weights, self.beta))
        var = la.quadratic_form(self.vcov, list(weights))
        se = math.sqrt(max(var, 0.0))
        crit = t_quantile(0.975, self.df_resid)
        tstat = est / se if se > 0 else float("nan")
        return {
            "estimate": est,
            "std_error": se,
            "t_value": tstat,
            "p_value": t_two_sided(tstat, self.df_resid) if se > 0 else float("nan"),
            "ci_low": est - crit * se,
            "ci_high": est + crit * se,
            "ci_level": 0.95,
        }


def fit_ols(x: Sequence[Sequence[float]], y: Sequence[float], names: Sequence[str]) -> Fit:
    beta, xtx_inv, rss = la.lstsq(x, y)
    fitted = [sum(a * b for a, b in zip(row, beta)) for row in x]
    resid = [yy - ff for yy, ff in zip(y, fitted)]
    n = len(y)
    k = len(beta)
    vcov = [[xtx_inv[i][j] * rss / (n - k) for j in range(k)] for i in range(k)]
    return Fit(
        names=list(names),
        beta=beta,
        vcov=vcov,
        resid=resid,
        fitted=fitted,
        rss=rss,
        n=n,
        k=k,
        df_resid=n - k,
    )


def hac_vcov(
    fit: Fit,
    x: Sequence[Sequence[float]],
    max_lag: Optional[int] = None,
    adjust: bool = True,
) -> List[List[float]]:
    """Newey-West (1987) Bartlett-kernel HAC covariance.

    Mirrors ``sandwich::NeweyWest(lm, prewhite = FALSE, adjust = TRUE)``:
    the default bandwidth is ``floor(4 * (n/100)**(2/9))`` and the finite
    sample correction is ``n / (n - k)``.
    """
    n = len(fit.resid)
    k = len(fit.beta)
    if max_lag is None:
        max_lag = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    max_lag = int(max_lag)
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    max_lag = min(max_lag, n - 1)
    p = len(x[0])
    # Bread: (X'X)^-1
    xtx = [[sum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    xtx_inv = _inverse(xtx)
    scores = [[x[i][a] * fit.resid[i] for a in range(p)] for i in range(n)]
    meat = [[0.0] * p for _ in range(p)]
    for i in range(n):
        si = scores[i]
        for a in range(p):
            sia = si[a]
            row = meat[a]
            for b in range(p):
                row[b] += sia * si[b]
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = 0.0
        for i in range(lag, n):
            si = scores[i]
            sj = scores[i - lag]
            for a in range(p):
                sia = si[a]
                row = meat[a]
                for b in range(p):
                    row[b] += weight * sia * sj[b]
        for i in range(lag, n):
            si = scores[i]
            sj = scores[i - lag]
            for a in range(p):
                sjb = sj[a]
                row = meat[a]
                for b in range(p):
                    row[b] += weight * sjb * si[b]
    middle = la.mat_mul(la.mat_mul(xtx_inv, meat), xtx_inv)
    scale = n / (n - k) if adjust and n > k else 1.0
    return [[middle[i][j] * scale for j in range(p)] for i in range(p)]


def cluster_vcov(
    fit: Fit,
    x: Sequence[Sequence[float]],
    groups: Sequence[str],
) -> List[List[float]]:
    """CR1 cluster-robust covariance (``sandwich::vcovCL(type = "HC1")``).

    Applies the ``G/(G-1) * (n-1)/(n-k)`` finite-sample correction.
    """
    n = len(groups)
    if n != len(fit.resid):
        raise ValueError("group vector length mismatch")
    k = len(fit.beta)
    p = len(x[0])
    xtx = [[sum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    xtx_inv = _inverse(xtx)
    buckets: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        buckets.setdefault(g, []).append(i)
    meat = [[0.0] * p for _ in range(p)]
    for indices in buckets.values():
        score = [0.0] * p
        for i in indices:
            ei = fit.resid[i]
            for a in range(p):
                score[a] += x[i][a] * ei
        for a in range(p):
            sa = score[a]
            row = meat[a]
            for b in range(p):
                row[b] += sa * score[b]
    middle = la.mat_mul(la.mat_mul(xtx_inv, meat), xtx_inv)
    g_count = len(buckets)
    if g_count < 2:
        raise ValueError("cluster-robust SEs need at least two clusters")
    scale = (g_count / (g_count - 1.0)) * ((n - 1.0) / (n - k))
    return [[middle[i][j] * scale for j in range(p)] for i in range(p)]


def _inverse(a: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise la.LinearAlgebraError("singular matrix in covariance computation")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [rv - factor * cv for rv, cv in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def durbin_watson(resid: Sequence[float]) -> float:
    num = sum((resid[i] - resid[i - 1]) ** 2 for i in range(1, len(resid)))
    den = sum(e * e for e in resid)
    return num / den if den > 0 else float("nan")


def autocorrelations(resid: Sequence[float], max_lag: int = 4) -> List[float]:
    n = len(resid)
    mean = sum(resid) / n
    den = sum((e - mean) ** 2 for e in resid)
    out: List[float] = []
    for lag in range(1, max_lag + 1):
        if lag >= n or den == 0.0:
            out.append(float("nan"))
            continue
        num = sum((resid[i] - mean) * (resid[i - lag] - mean) for i in range(lag, n))
        out.append(num / den)
    return out


def ljung_box(resid: Sequence[float], lags: int = 4) -> dict:
    """Ljung-Box Q statistic and chi-square p-value."""
    n = len(resid)
    acf = autocorrelations(resid, lags)
    q = 0.0
    used = 0
    for k, r in enumerate(acf, start=1):
        if math.isfinite(r):
            q += r * r / (n - k)
            used += 1
    if n <= 1 or used == 0:
        return {"statistic": float("nan"), "df": 0, "p_value": float("nan"), "lags": lags}
    q *= n * (n + 2)
    return {
        "statistic": q,
        "df": used,
        "p_value": chi2_sf(q, used),
        "lags": lags,
    }


@dataclass
class GlsResult:
    fit: Fit
    rho: float
    method: str
    log_likelihood: float
    aic: float
    bic: float
    sigma: float
    scale_variance: float
    log_det_r: float
    log_det_xtx: float
    extras: Dict[str, float] = field(default_factory=dict)


def _ar1_matrix(times: Sequence[float], rho: float) -> List[List[float]]:
    n = len(times)
    return [
        [rho ** abs(times[i] - times[j]) for j in range(n)]
        for i in range(n)
    ]


def _gls_profile(
    x: Sequence[Sequence[float]],
    y: Sequence[float],
    times: Sequence[float],
    rho: float,
    method: str,
) -> tuple:
    n = len(y)
    p = len(x[0])
    r = _ar1_matrix(times, rho)
    low = la.chol_factor(r)
    ri_y = la.chol_solve_factor(low, list(y))
    # beta = (X'R^-1X)^-1 X'R^-1 y using the same Cholesky factor.
    ri_x = [[0.0] * p for _ in range(n)]
    for j in range(p):
        col = la.chol_solve_factor(low, [x[i][j] for i in range(n)])
        for i in range(n):
            ri_x[i][j] = col[i]
    xtri = la.mat_transpose(ri_x)
    xtri_x = la.mat_mul(xtri, x)
    xtri_y = la.mat_vec(xtri, y)
    beta = la.chol_solve(xtri_x, xtri_y)
    resid = [y[i] - sum(x[i][j] * beta[j] for j in range(p)) for i in range(n)]
    squared = la.chol_solve_factor(low, resid)
    s = sum(e * rr for e, rr in zip(resid, squared))
    ld_r = la.chol_logdet_factor(low)
    ld_xtx = la.chol_logdet(xtri_x)
    return beta, resid, s, ld_r, ld_xtx, xtri_x, ri_y


def _profile_loglik(s: float, ld_r: float, ld_xtx: float, n: int, p: int, method: str) -> float:
    if method == "ml":
        sigma2 = s / n
        return -0.5 * (n * (math.log(2.0 * math.pi) + 1.0) + n * math.log(sigma2) + ld_r)
    ndf = n - p
    sigma2 = s / ndf
    return -0.5 * (
        ndf * (math.log(2.0 * math.pi) + math.log(sigma2) + 1.0) + ld_r + ld_xtx
    )


def _brent_max(f, lo: float, hi: float, tol: float = 1e-11, max_iter: int = 200) -> float:
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def fit_ar1_gls(
    x: Sequence[Sequence[float]],
    y: Sequence[float],
    times: Sequence[float],
    names: Sequence[str],
    method: str = "ml",
) -> GlsResult:
    """AR(1) GLS by exact profile likelihood, matching ``nlme::gls``.

    ``method`` is ``"ml"`` or ``"reml"``.  The correlation is
    ``rho ** |t_i - t_j|`` and ``rho`` is estimated on (-0.999, 0.999).
    """
    method = method.lower()
    if method not in ("ml", "reml"):
        raise ValueError("method must be 'ml' or 'reml'")
    n = len(y)
    p = len(x[0])

    def objective(rho: float) -> float:
        try:
            _, _, s, ld_r, ld_xtx, _, _ = _gls_profile(x, y, times, rho, method)
        except la.LinearAlgebraError:
            return float("-inf")
        return _profile_loglik(s, ld_r, ld_xtx, n, p, method)

    grid = [i / 20.0 for i in range(-19, 20)]
    best_rho = 0.0
    best_val = float("-inf")
    for rho in grid:
        val = objective(rho)
        if val > best_val:
            best_val = val
            best_rho = rho
    lo = max(-0.999, best_rho - 0.05)
    hi = min(0.999, best_rho + 0.05)
    rho = _brent_max(objective, lo, hi)

    beta, resid, s, ld_r, ld_xtx, xtri_x, _ = _gls_profile(x, y, times, rho, method)
    xtri_x_inv = _inverse(xtri_x)
    ndf = n - p
    sigma2 = s / ndf
    vcov = [[xtri_x_inv[i][j] * sigma2 for j in range(p)] for i in range(p)]
    fitted = [sum(x[i][j] * beta[j] for j in range(p)) for i in range(n)]
    rss = sum(e * e for e in resid)
    fit = Fit(
        names=list(names),
        beta=beta,
        vcov=vcov,
        resid=resid,
        fitted=fitted,
        rss=rss,
        n=n,
        k=p,
        df_resid=ndf,
    )
    ll = _profile_loglik(s, ld_r, ld_xtx, n, p, method)
    df_models = p + 2  # coefficients + residual scale + rho, as in nlme
    aic = -2.0 * ll + 2.0 * df_models
    bic = -2.0 * ll + df_models * math.log(n if method == "ml" else n - p)
    sigma = math.sqrt(s / (n if method == "ml" else n - p))
    return GlsResult(
        fit=fit,
        rho=rho,
        method=method,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        sigma=sigma,
        scale_variance=sigma2,
        log_det_r=ld_r,
        log_det_xtx=ld_xtx,
        extras={"restricted_log_likelihood": ll if method == "reml" else float("nan")},
    )


def joint_wald(fit: Fit, weights: Sequence[Sequence[float]]) -> dict:
    """Cluster-robust Wald test that R beta = 0 for a set of linear restrictions."""
    q = len(weights)
    if q == 0:
        return {"statistic": float("nan"), "df_num": 0, "df_den": 0, "p_value": float("nan")}
    p = len(fit.beta)
    rv = la.mat_mul(weights, fit.vcov)
    rvr = la.mat_mul(rv, la.mat_transpose(weights))
    rb = [sum(w[i] * fit.beta[i] for i in range(p)) for w in weights]
    try:
        inv = _inverse(rvr)
    except la.LinearAlgebraError:
        return {
            "statistic": 0.0,
            "wald": 0.0,
            "df_num": q,
            "df_den": fit.df_resid,
            "p_value": 1.0,
            "note": (
                "restriction covariance is singular (degenerate or collinear "
                "cluster scores); the joint test is not informative"
            ),
        }
    wald = sum(rb[i] * sum(inv[i][j] * rb[j] for j in range(q)) for i in range(q))
    fstat = wald / q
    return {
        "statistic": fstat,
        "wald": wald,
        "df_num": q,
        "df_den": fit.df_resid,
        "p_value": f_sf(fstat, q, fit.df_resid),
    }
