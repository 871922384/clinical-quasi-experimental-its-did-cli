"""Human-readable console formatting for engine results."""

from __future__ import annotations

from typing import Iterable, List, Sequence

SE_LABELS = {
    "ols": "OLS",
    "newey-west": "Newey-West HAC",
    "ar1-gls": "AR(1) GLS",
    "cluster": "group-clustered CR1",
}


def _num(value: float, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if value != value:
        return "NA"
    if abs(value) >= 1e6 or (value != 0 and abs(value) < 1e-4):
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def _p(value: float) -> str:
    if value is None or value != value:
        return "NA"
    if value < 1e-4:
        return "<0.0001"
    return f"{value:.4f}"


def _rule(width: int = 78) -> str:
    return "-" * width


def _coef_table(rows: Sequence[dict], terms: Iterable[str] | None = None) -> List[str]:
    selected = rows
    if terms is not None:
        wanted = set(terms)
        selected = [row for row in rows if row["term"] in wanted]
    header = f"{'Term':<22}{'Estimate':>12}{'Std.Err':>11}{'t':>9}{'p':>10}{'95% CI':>24}"
    lines = [header, _rule(len(header))]
    for row in selected:
        ci = f"[{_num(row['ci_low'], 3)}, {_num(row['ci_high'], 3)}]"
        lines.append(
            f"{row['term']:<22}{_num(row['estimate'], 4):>12}{_num(row['std_error'], 4):>11}"
            f"{_num(row['t_value'], 2):>9}{_p(row['p_value']):>10}{ci:>24}"
        )
    return lines


def format_its(result: dict) -> str:
    lines: List[str] = []
    lines.append("Clinical interrupted time series (segmented regression)")
    lines.append(
        f"Observations: {result['n_observations']} "
        f"(pre {result['n_pre']}, post {result['n_post']})   "
        f"Intervention at t = {result['intervention_time']:g}   "
        f"SE: {SE_LABELS.get(result['se_method'], result['se_method'])}"
    )
    lines.append("")
    lines.extend(_coef_table(result["coefficients"]))
    fit = result["model_fit"]
    ac = result["autocorrelation"]
    lines.append("")
    lines.append(
        f"R-squared {_num(fit['r_squared'], 4)}   adj. {_num(fit['adjusted_r_squared'], 4)}   "
        f"residual SE {_num(fit['residual_std_error'], 4)}   df {fit['df_residual']}"
    )
    if result.get("ar1"):
        ar = result["ar1"]
        lines.append(
            f"AR(1) rho {_num(ar['rho'], 6)} ({ar['method'].upper()})   "
            f"logLik {_num(ar['log_likelihood'], 4)}   AIC {_num(ar['aic'], 3)}   "
            f"BIC {_num(ar['bic'], 3)}   sigma {_num(ar['sigma'], 4)}"
        )
    else:
        lb = ac["ljung_box"]
        lines.append(
            f"Durbin-Watson {_num(ac['durbin_watson'], 4)}   "
            f"Ljung-Box Q({lb['lags']}) {_num(lb['statistic'], 3)}   p {_p(lb['p_value'])}"
        )
    lines.append("")
    level = result["effects"]["immediate_level_change"]
    slope = result["effects"]["slope_change"]
    lines.append(
        f"Immediate level change {_num(level['estimate'], 4)} "
        f"[{_num(level['ci_low'], 3)}, {_num(level['ci_high'], 3)}]   "
        f"slope change {_num(slope['estimate'], 4)} "
        f"[{_num(slope['ci_low'], 3)}, {_num(slope['ci_high'], 3)}]"
    )
    lines.append("")
    lines.append(f"{'Horizon':>8}{'Time':>8}{'Counterfactual':>16}{'Effect':>12}{'95% CI':>22}{'Rel. %':>10}")
    for item in result["effects"]["horizons"]:
        eff = item["absolute_effect"]
        rel = item["relative_percent"]
        ci = f"[{_num(eff['ci_low'], 3)}, {_num(eff['ci_high'], 3)}]"
        lines.append(
            f"{item['horizon']:>8}{_num(item['time'], 1):>8}{_num(item['counterfactual'], 3):>16}"
            f"{_num(eff['estimate'], 4):>12}{ci:>22}{_num(rel['estimate'], 2):>10}"
        )
    lines.append("")
    lines.append("Interpretation: coefficients describe associations in an observational")
    lines.append("segmented regression; they are not causal treatment effects.")
    return "\n".join(lines)


def format_cits(result: dict) -> str:
    lines: List[str] = []
    lines.append("Controlled interrupted time series (two-group segmented regression)")
    lines.append(
        f"Observations: {result['n_observations']} "
        f"(control {result['n_control']}, treated {result['n_treated']}; "
        f"pre {result['n_pre']}, post {result['n_post']})   "
        f"Intervention at t = {result['intervention_time']:g}   "
        f"SE: {SE_LABELS.get(result['se_method'], result['se_method'])}"
    )
    lines.append("")
    lines.extend(_coef_table(result["coefficients"]))
    lines.append("")
    eff = result["effects"]
    for key, label in (
        ("pre_slope_difference", "Pre-intervention slope difference (group x time)"),
        ("immediate_differential_level_change", "Immediate differential level change"),
        ("differential_slope_change", "Differential slope change"),
    ):
        item = eff[key]
        lines.append(
            f"{label:<52}{_num(item['estimate'], 4):>10} "
            f"[{_num(item['ci_low'], 3)}, {_num(item['ci_high'], 3)}]  p {_p(item['p_value'])}"
        )
    lines.append("")
    lines.append(
        "Control slope " + _num(eff["control_group"]["time"], 4)
        + "   treated slope " + _num(eff["treated_group"]["time"], 4)
        + "   control level change " + _num(eff["control_group"]["post"], 4)
        + "   treated level change " + _num(eff["treated_group"]["post"], 4)
    )
    note = result["diagnostics"].get("note")
    if note:
        lines.append("")
        lines.append("Note: " + note)
    return "\n".join(lines)


def format_did(result: dict) -> str:
    lines: List[str] = []
    lines.append("Difference-in-differences (two-way fixed effects)")
    lines.append(
        f"Units: {result['n_units']} ({result['n_treated_units']} treated, "
        f"{result['n_control_units']} control)   Periods: {result['n_periods']}   "
        f"Observations: {result['n_observations']}   Adoption: t = {result['treatment_time']:g}"
    )
    lines.append(f"SE: {result['se_method']}")
    lines.append("")
    att = result["att"]
    lines.append(
        f"ATT {_num(att['estimate'], 4)}   CR1 SE {_num(att['std_error'], 4)}   "
        f"t {_num(att['t_value'], 3)}   p {_p(att['p_value'])}   "
        f"95% CI [{_num(att['ci_low'], 3)}, {_num(att['ci_high'], 3)}]"
    )
    fit = result["model_fit"]
    lines.append(
        f"R-squared {_num(fit['r_squared'], 4)}   residual SE {_num(fit['residual_std_error'], 4)}   "
        f"df {fit['df_residual']}"
    )
    event = result.get("event_study")
    if event:
        lines.append("")
        lines.append("Event study (reference tau = " + str(event["reference_period"]) + ")")
        header = f"{'tau':>6}{'Estimate':>12}{'Std.Err':>11}{'95% CI':>24}"
        lines.append(header)
        lines.append(_rule(len(header)))
        for row in event["coefficients"]:
            ci = f"[{_num(row['ci_low'], 3)}, {_num(row['ci_high'], 3)}]"
            lines.append(
                f"{row['tau']:>6}{_num(row['estimate'], 4):>12}"
                f"{_num(row['std_error'], 4):>11}{ci:>24}"
            )
        pt = event["pre_trend_test"]
        lines.append("")
        lines.append(
            f"Joint pre-trend test: F({pt['df_num']}, {pt['df_den']}) = "
            f"{_num(pt['statistic'], 4)}, p = {_p(pt['p_value'])}"
        )
        lines.append("H0: all pre-treatment event coefficients (tau < -1) are zero.")
    lines.append("")
    lines.append("Interpretation: DiD assumes parallel trends absent the intervention;")
    lines.append("the pre-trend test is diagnostic, not proof of that assumption.")
    return "\n".join(lines)


def format_engines(engines: Sequence[dict]) -> str:
    lines = ["Available analytical engines:", ""]
    for engine in engines:
        lines.append(f"  {engine['name']:<18}{engine['description']}")
        lines.append(f"  {'':<18}SE: {', '.join(engine['se_methods'])}")
    return "\n".join(lines)
