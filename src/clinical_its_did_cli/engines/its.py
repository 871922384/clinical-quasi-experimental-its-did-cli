"""Single-group Interrupted Time Series (segmented regression)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .._data import DataError, Table
from .._distributions import t_quantile
from .._stats import (
    Fit,
    autocorrelations,
    durbin_watson,
    fit_ar1_gls,
    fit_ols,
    hac_vcov,
    ljung_box,
)
from ._common import (
    adjusted_r_squared,
    covariate_columns,
    derive_post,
    horizon_list,
    ordered_index,
    r_squared,
    season_design,
    take,
)

SE_METHODS = ("ols", "newey-west", "ar1-gls")


def build_design(
    times: Sequence[float],
    post: Sequence[int],
    t0: float,
    covariates: Sequence[Sequence[float]],
    covariate_names: Sequence[str],
    season_columns: Sequence[Sequence[float]],
    season_names: Sequence[str],
) -> tuple:
    rows: List[List[float]] = []
    names = ["intercept", "time", "post", "time_after"] + list(covariate_names) + list(season_names)
    for i, t in enumerate(times):
        time_after = (t - t0) if post[i] else 0.0
        row = [1.0, t, float(post[i]), time_after]
        row.extend(cov[i] for cov in covariates)
        row.extend(col[i] for col in season_columns)
        rows.append(row)
    return rows, names


def run_its(
    table: Table,
    *,
    time_col: str = "time",
    outcome_col: str = "outcome",
    post_col: Optional[str] = None,
    intervention_time: Optional[float] = None,
    covariates: Sequence[str] = (),
    season_period: Optional[float] = None,
    season_harmonics: int = 1,
    se: str = "ols",
    max_lag: Optional[int] = None,
    gls_method: str = "ml",
    horizons: Sequence[int] = (3, 6, 12),
) -> dict:
    if se not in SE_METHODS:
        raise DataError(f"unknown SE method {se!r}; choose from {', '.join(SE_METHODS)}")
    times, order = ordered_index(table, time_col)
    y = take(table.float_column(outcome_col), order)
    post, t0 = derive_post(table, times, order, post_col, intervention_time)
    cov_cols, cov_names = covariate_columns(table, covariates, order)
    season_cols, season_names = season_design(times, season_period, season_harmonics)
    x, names = build_design(times, post, t0, cov_cols, cov_names, season_cols, season_names)
    if len(y) - len(names) < 1:
        raise DataError(
            f"not enough observations ({len(y)}) for {len(names)} parameters"
        )

    gls = None
    if se == "ar1-gls":
        gls = fit_ar1_gls(x, y, times, names, method=gls_method)
        fit = gls.fit
    else:
        fit = fit_ols(x, y, names)
        if se == "newey-west":
            fit.vcov = hac_vcov(fit, x, max_lag=max_lag)

    series = {
        "time": times,
        "observed": y,
        "fitted": fit.fitted,
        "post": post,
        "counterfactual": [],
        "ci_low": [],
        "ci_high": [],
    }
    crit = t_quantile(0.975, fit.df_resid)
    idx = {name: i for i, name in enumerate(names)}
    for i, t in enumerate(times):
        row = [0.0] * len(names)
        row[idx["intercept"]] = 1.0
        row[idx["time"]] = t
        for name in cov_names + season_names:
            row[idx[name]] = x[i][idx[name]]
        cf = sum(a * b for a, b in zip(row, fit.beta))
        series["counterfactual"].append(cf)
        se_fit = math.sqrt(max(_qform(fit.vcov, row), 0.0))
        series["ci_low"].append(fit.fitted[i] - crit * se_fit)
        series["ci_high"].append(fit.fitted[i] + crit * se_fit)

    effects = {
        "immediate_level_change": fit.linear_combination(_unit_weights(names, "post")),
        "slope_change": fit.linear_combination(_unit_weights(names, "time_after")),
        "horizons": [],
    }
    for horizon in horizons:
        t_h = t0 + horizon - 1
        cf_row = [0.0] * len(names)
        cf_row[idx["intercept"]] = 1.0
        cf_row[idx["time"]] = t_h
        for name in cov_names:
            cf_row[idx[name]] = x[-1][idx[name]]
        if season_names:
            angle_cols, _ = season_design([t_h], season_period, season_harmonics)
            for name, col in zip(season_names, angle_cols):
                cf_row[idx[name]] = col[0]
        eff_row = list(cf_row)
        eff_row[idx["post"]] = 1.0
        eff_row[idx["time_after"]] = float(horizon - 1)
        effect = sum((a - b) * beta for a, b, beta in zip(eff_row, cf_row, fit.beta))
        cf_value = sum(a * b for a, b in zip(cf_row, fit.beta))
        # Delta method for the effect and for the relative change effect/cf.
        grad_ratio = [
            (eff_row[j] - cf_row[j]) / cf_value
            - effect * cf_row[j] / (cf_value * cf_value)
            for j in range(len(names))
        ]
        ratio = effect / cf_value * 100.0 if cf_value != 0.0 else float("nan")
        grad_ratio = [g * 100.0 for g in grad_ratio]
        ratio_se = math.sqrt(max(_qform(fit.vcov, grad_ratio), 0.0)) if cf_value != 0 else float("nan")
        effect_stats = fit.linear_combination(
            [eff_row[j] - cf_row[j] for j in range(len(names))]
        )
        effects["horizons"].append(
            {
                "horizon": horizon,
                "time": t_h,
                "counterfactual": cf_value,
                "predicted": cf_value + effect,
                "absolute_effect": effect_stats,
                "relative_percent": {
                    "estimate": ratio,
                    "std_error": ratio_se,
                    "ci_low": ratio - crit * ratio_se if math.isfinite(ratio_se) else float("nan"),
                    "ci_high": ratio + crit * ratio_se if math.isfinite(ratio_se) else float("nan"),
                },
            }
        )

    r2 = r_squared(fit.rss, y)
    acf = autocorrelations(fit.resid, 4)
    out = {
        "engine": "its",
        "model": "segmented regression (single-group interrupted time series)",
        "se_method": se,
        "n_observations": len(y),
        "n_pre": post.count(0),
        "n_post": post.count(1),
        "intervention_time": t0,
        "time_range": [times[0], times[-1]],
        "coefficients": fit.coefficient_rows(),
        "model_fit": {
            "r_squared": r2,
            "adjusted_r_squared": adjusted_r_squared(r2, len(y), len(names)),
            "residual_std_error": fit.sigma,
            "rss": fit.rss,
            "df_residual": fit.df_resid,
        },
        "autocorrelation": {
            "durbin_watson": durbin_watson(fit.resid),
            "acf_lag_1": acf[0],
            "acf_lag_2": acf[1],
            "acf_lag_3": acf[2],
            "acf_lag_4": acf[3],
            "ljung_box": ljung_box(fit.resid, 4),
        },
        "ar1": None,
        "effects": effects,
        "series": series,
    }
    if gls is not None:
        out["ar1"] = {
            "rho": gls.rho,
            "method": gls.method,
            "log_likelihood": gls.log_likelihood,
            "aic": gls.aic,
            "bic": gls.bic,
            "sigma": gls.sigma,
        }
    return out


def _unit_weights(names: Sequence[str], target: str) -> List[float]:
    return [1.0 if name == target else 0.0 for name in names]


def _qform(vcov: Sequence[Sequence[float]], weights: Sequence[float]) -> float:
    return sum(
        weights[i] * weights[j] * vcov[i][j]
        for i in range(len(weights))
        for j in range(len(weights))
    )
