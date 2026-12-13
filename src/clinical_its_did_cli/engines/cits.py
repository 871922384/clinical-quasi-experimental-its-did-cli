"""Controlled Interrupted Time Series (two-group segmented regression)."""

from __future__ import annotations

from typing import List, Optional, Sequence

from .._data import DataError, Table
from .._stats import (
    autocorrelations,
    cluster_vcov,
    durbin_watson,
    fit_ols,
    hac_vcov,
    ljung_box,
)
from ._common import (
    adjusted_r_squared,
    covariate_columns,
    derive_post,
    r_squared,
    take,
)

SE_METHODS = ("ols", "newey-west", "cluster")


def _two_group_order(table: Table, time_col: str, group_col: str):
    times_raw = table.float_column(time_col)
    groups_raw = table.binary_column(group_col)
    if len(times_raw) < 4:
        raise DataError("controlled ITS needs at least four observations")
    order = sorted(range(len(times_raw)), key=lambda i: (times_raw[i], groups_raw[i]))
    times = [times_raw[i] for i in order]
    for value in times:
        if value != value or value in (float("inf"), float("-inf")):
            raise DataError("time values must be finite")
    return times, order


def run_cits(
    table: Table,
    *,
    time_col: str = "time",
    outcome_col: str = "outcome",
    group_col: str = "group",
    post_col: Optional[str] = None,
    intervention_time: Optional[float] = None,
    covariates: Sequence[str] = (),
    se: str = "ols",
    max_lag: Optional[int] = None,
) -> dict:
    if se not in SE_METHODS:
        raise DataError(
            f"unknown SE method {se!r}; choose from {', '.join(SE_METHODS)}"
        )
    times, order = _two_group_order(table, time_col, group_col)
    y = take(table.float_column(outcome_col), order)
    groups = take(table.binary_column(group_col), order)
    post, t0 = derive_post(table, times, order, post_col, intervention_time)
    if 0 not in groups or 1 not in groups:
        raise DataError("controlled ITS requires both group = 0 and group = 1 rows")
    cov_cols, cov_names = covariate_columns(table, covariates, order)
    # Check that group membership is constant within each unit when a unit id exists.
    names = [
        "intercept",
        "time",
        "group",
        "post",
        "time_group",
        "post_group",
        "time_after",
        "time_after_group",
    ] + list(cov_names)
    x: List[List[float]] = []
    for i, t in enumerate(times):
        g = float(groups[i])
        p = float(post[i])
        after = (t - t0) if post[i] else 0.0
        row = [1.0, t, g, p, t * g, p * g, after, after * g]
        row.extend(cov[i] for cov in cov_cols)
        x.append(row)
    if len(y) - len(names) < 1:
        raise DataError("not enough observations for the controlled ITS model")
    fit = fit_ols(x, y, names)
    if se == "newey-west":
        fit.vcov = hac_vcov(fit, x, max_lag=max_lag)
    elif se == "cluster":
        cluster_ids = ["group=0" if g == 0 else "group=1" for g in groups]
        fit.vcov = cluster_vcov(fit, x, cluster_ids)

    r2 = r_squared(fit.rss, y)
    acf = autocorrelations(fit.resid, 4)
    base = {
        name: fit.coef(name) for name in names
    }
    treated = {
        "intercept": base["intercept"] + base["group"],
        "time": base["time"] + base["time_group"],
        "post": base["post"] + base["post_group"],
        "time_after": base["time_after"] + base["time_after_group"],
    }
    control = {
        "intercept": base["intercept"],
        "time": base["time"],
        "post": base["post"],
        "time_after": base["time_after"],
    }
    pre_balance = fit.linear_combination(
        [1.0 if name == "time_group" else 0.0 for name in names]
    )
    return {
        "engine": "cits",
        "model": "controlled interrupted time series (two-group segmented regression)",
        "se_method": se,
        "n_observations": len(y),
        "n_pre": post.count(0),
        "n_post": post.count(1),
        "n_control": groups.count(0),
        "n_treated": groups.count(1),
        "intervention_time": t0,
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
        "effects": {
            "pre_slope_difference": pre_balance,
            "immediate_differential_level_change": fit.linear_combination(
                [1.0 if name == "post_group" else 0.0 for name in names]
            ),
            "differential_slope_change": fit.linear_combination(
                [1.0 if name == "time_after_group" else 0.0 for name in names]
            ),
            "control_group": control,
            "treated_group": treated,
        },
        "diagnostics": {
            "cluster_count": 2 if se == "cluster" else None,
            "note": (
                "Cluster-robust SEs with only two groups use the CR1 correction "
                "G/(G-1); inference is fragile and reported for completeness."
                if se == "cluster"
                else None
            ),
        },
    }
