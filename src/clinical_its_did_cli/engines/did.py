"""Difference-in-Differences: two-way fixed effects and event studies."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .._data import DataError, Table, require_balanced_panel
from .._stats import Fit, cluster_vcov, fit_ols, joint_wald
from ._common import adjusted_r_squared, r_squared


def _panel(table: Table, unit_col: str, time_col: str) -> Tuple[List[str], List[float], List[int]]:
    units = table.string_column(unit_col)
    times = table.float_column(time_col)
    order = sorted(range(len(units)), key=lambda i: (units[i], times[i]))
    return units, times, order


def run_did(
    table: Table,
    *,
    unit_col: str = "unit",
    time_col: str = "time",
    outcome_col: str = "outcome",
    treated_col: str = "treated",
    post_col: str = "post",
    covariates: Sequence[str] = (),
    event_study: bool = False,
    reference_period: int = -1,
) -> dict:
    units_raw, times_raw, order = _panel(table, unit_col, time_col)
    units = [units_raw[i] for i in order]
    times = [times_raw[i] for i in order]
    y = [table.float_column(outcome_col)[i] for i in order]
    treated = [table.binary_column(treated_col)[i] for i in order]
    post = [table.binary_column(post_col)[i] for i in order]
    cov_values = {name: [table.float_column(name)[i] for i in order] for name in covariates}
    require_balanced_panel(units, times)

    unit_levels = sorted(set(units))
    time_levels = sorted(set(times))
    treated_units = {u for u, tr in zip(units, treated) if tr == 1}
    control_units = {u for u, tr in zip(units, treated) if tr == 0}
    if not treated_units:
        raise DataError("no treated units found")
    if not control_units:
        raise DataError("difference-in-differences requires never-treated control units")
    for u in unit_levels:
        flags = {tr for uu, tr in zip(units, treated) if uu == u}
        if len(flags) > 1:
            raise DataError(f"treated status varies within unit {u!r}")

    # Treatment date: first period with post == 1 for each treated unit.
    treatment_times: Dict[str, float] = {}
    for u in sorted(treated_units):
        rows = [(t, p) for uu, t, p in zip(units, times, post) if uu == u]
        flags = [p for _, p in rows]
        if all(p == 0 for p in flags):
            raise DataError(f"treated unit {u!r} has no post-intervention period")
        for i in range(1, len(flags)):
            if flags[i] < flags[i - 1]:
                raise DataError(f"post indicator is not monotone within unit {u!r}")
        first = next(t for t, p in rows if p == 1)
        treatment_times[u] = first
    distinct_t0 = sorted(set(treatment_times.values()))
    if len(distinct_t0) > 1:
        raise DataError(
            "this engine supports a single common adoption date; "
            f"found multiple treatment dates: {distinct_t0}"
        )
    t0 = distinct_t0[0]

    names = ["intercept"]
    names += [f"unit[{u}]" for u in unit_levels[1:]]
    names += [f"time[{t:g}]" for t in time_levels[1:]]
    names.append("treated:post")
    names += list(covariates)

    def base_row(i: int) -> List[float]:
        u = units[i]
        t = times[i]
        row = [1.0]
        row += [1.0 if u == level else 0.0 for level in unit_levels[1:]]
        row += [1.0 if t == level else 0.0 for level in time_levels[1:]]
        row.append(float(treated[i] * post[i]))
        row += [cov_values[name][i] for name in covariates]
        return row

    x = [base_row(i) for i in range(len(y))]
    if len(y) - len(names) < 1:
        raise DataError("not enough observations for unit and time fixed effects")
    fit = fit_ols(x, y, names)
    fit.vcov = cluster_vcov(fit, x, units)
    att = fit.linear_combination([1.0 if n == "treated:post" else 0.0 for n in names])

    result: dict = {
        "engine": "did",
        "model": "two-way fixed effects difference-in-differences",
        "n_observations": len(y),
        "n_units": len(unit_levels),
        "n_periods": len(time_levels),
        "n_treated_units": len(treated_units),
        "n_control_units": len(control_units),
        "treatment_time": t0,
        "se_method": "cluster-robust CR1 (unit)",
        "coefficients": fit.coefficient_rows(),
        "att": att,
        "model_fit": {
            "r_squared": r_squared(fit.rss, y),
            "adjusted_r_squared": adjusted_r_squared(r_squared(fit.rss, y), len(y), len(names)),
            "residual_std_error": fit.sigma,
            "rss": fit.rss,
            "df_residual": fit.df_resid,
        },
        "event_study": None,
    }
    if event_study:
        result["event_study"] = _event_study(
            units, times, y, treated, post, covariates, cov_values,
            unit_levels, time_levels, t0, reference_period,
        )
    return result


def _event_study(
    units: Sequence[str],
    times: Sequence[float],
    y: Sequence[float],
    treated: Sequence[int],
    post: Sequence[int],
    covariates: Sequence[str],
    cov_values: Dict[str, List[float]],
    unit_levels: Sequence[str],
    time_levels: Sequence[float],
    t0: float,
    reference_period: int,
) -> dict:
    taus: List[int] = []
    tau_by_row: List[int] = []
    for i, t in enumerate(times):
        delta = t - t0
        rounded = int(round(delta))
        if abs(delta - rounded) > 1e-9:
            raise DataError("event study requires integer-spaced time values")
        tau_by_row.append(rounded)
        if treated[i] == 1 and rounded not in taus:
            taus.append(rounded)
    taus = sorted(taus)
    if reference_period not in taus:
        raise DataError(
            f"reference period tau = {reference_period} is not observed; "
            f"available taus: {taus}"
        )
    pre_taus = [tau for tau in taus if tau < reference_period]
    if not pre_taus:
        raise DataError("event study needs at least one pre-treatment lead (tau < -1)")

    event_taus = [tau for tau in taus if tau != reference_period]
    names = ["intercept"]
    names += [f"unit[{u}]" for u in unit_levels[1:]]
    names += [f"time[{t:g}]" for t in time_levels[1:]]
    names += [f"event_tau_{tau}" for tau in event_taus]
    names += list(covariates)
    x: List[List[float]] = []
    for i in range(len(y)):
        u = units[i]
        t = times[i]
        row = [1.0]
        row += [1.0 if u == level else 0.0 for level in unit_levels[1:]]
        row += [1.0 if t == level else 0.0 for level in time_levels[1:]]
        row += [
            1.0 if (treated[i] == 1 and tau_by_row[i] == tau) else 0.0
            for tau in event_taus
        ]
        row += [cov_values[name][i] for name in covariates]
        x.append(row)
    if len(y) - len(names) < 1:
        raise DataError("not enough observations for the event-study model")
    fit = fit_ols(x, y, names)
    fit.vcov = cluster_vcov(fit, x, units)
    rows = {row["term"]: row for row in fit.coefficient_rows()}
    event_rows = []
    for tau in event_taus:
        term = f"event_tau_{tau}"
        entry = dict(rows[term])
        entry["tau"] = tau
        entry["relative_period"] = tau
        event_rows.append(entry)
    pre_terms = [f"event_tau_{tau}" for tau in pre_taus]
    weights = [
        [1.0 if name == term else 0.0 for name in names] for term in pre_terms
    ]
    pretrend = joint_wald(fit, weights)
    pretrend["null"] = "all pre-treatment event coefficients (tau < -1) are zero"
    return {
        "reference_period": reference_period,
        "taus": event_taus,
        "pre_taus": pre_taus,
        "coefficients": event_rows,
        "pre_trend_test": pretrend,
        "n_event_terms": len(event_taus),
        "model_fit": {
            "r_squared": r_squared(fit.rss, y),
            "adjusted_r_squared": adjusted_r_squared(r_squared(fit.rss, y), len(y), len(names)),
            "residual_std_error": fit.sigma,
            "rss": fit.rss,
            "df_residual": fit.df_resid,
        },
    }
