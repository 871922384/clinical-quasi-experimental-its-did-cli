# clinical-its-did

[![CI](https://github.com/871922384/clinical-quasi-experimental-its-did-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-quasi-experimental-its-did-cli/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Zero-dependency Python CLI and library for **clinical quasi-experimental
evaluation**: interrupted time series (ITS), controlled ITS (CITS),
difference-in-differences (DiD) with two-way fixed effects, and event-study
parallel-trend diagnostics.

Built for health-services research, antimicrobial stewardship, hospital
quality-improvement evaluation, and AI coding agents. Every number is
cross-verified against R 4.6.1.

## Why this tool

- **Exact statistics, no black boxes.** Segmented regression, Newey-West
  (1987) Bartlett-kernel HAC, AR(1) GLS by profile likelihood, and CR1
  unit-clustered sandwich standard errors are implemented directly with the
  Python standard library and cross-checked against `stats::lm`,
  `nlme::gls`, and the published Newey-West and CR1 sandwich formulas.
- **Reproducible plots.** Publication-ready SVG output is generated in pure
  Python. Coordinates are snapped to six decimals before two-decimal
  formatting, so the same input produces byte-identical SVGs on macOS ARM64
  and Linux x86_64.
- **Agent friendly.** Stable JSON schema for every engine, explicit exit
  codes, and a `--r-code` flag that prints a runnable R reproduction script.
- **Compliance by design.** 100% synthetic example data (`SYN-` identifiers),
  no patient PHI, no clinical recommendations, no journal-metric claims.

## Install

```bash
python -m pip install .
clinical-its-did --version   # 1.0.0
```

Python 3.10 or newer. There are no third-party runtime dependencies.

## Quick start

```bash
# Single-group interrupted time series, AR(1) GLS
clinical-its-did its \
  --input examples/its_hand_hygiene_monthly.csv \
  --post post --se ar1-gls --horizons 3,6,12

# Newey-West HAC standard errors
clinical-its-did its \
  --input examples/its_hand_hygiene_monthly.csv \
  --post post --se newey-west --max-lag 4

# Controlled ITS with two groups
clinical-its-did cits \
  --input examples/cits_amr_stewardship.csv --post post --se ols

# Difference-in-differences with CR1 clustered SEs and an event study
clinical-its-did did \
  --input examples/did_readmission_panel.csv --event-study --json

# Reproducible SVG figures
clinical-its-did plot-its \
  --input examples/its_hand_hygiene_monthly.csv --post post \
  --se ar1-gls --output gallery/its_hand_hygiene_ar1.svg

clinical-its-did plot-event-study \
  --input examples/did_readmission_panel.csv \
  --output gallery/event_study_readmission.svg
```

The same models are available as a library:

```python
from clinical_its_did_cli import run_its
from clinical_its_did_cli._data import read_table

table = read_table("examples/its_hand_hygiene_monthly.csv")
result = run_its(table, post_col="post", se="ar1-gls")
print(result["effects"]["immediate_level_change"]["estimate"])
```

## Engines

| Engine | Model | Standard errors |
| --- | --- | --- |
| `its` | Segmented regression with optional covariates and Fourier seasonality | OLS, Newey-West HAC, AR(1) GLS (ML/REML) |
| `cits` | Two-group segmented regression with differential level and slope terms | OLS, Newey-West HAC, group-clustered CR1 |
| `did` | Two-way fixed effects DiD with unit and time FE | CR1 unit-clustered sandwich |
| `did --event-study` | Dynamic leads and lags with reference period `tau = -1` | CR1 unit-clustered sandwich, joint pre-trend Wald/F test |
| `plot-its` | Deterministic ITS SVG | any `its` SE method |
| `plot-event-study` | Deterministic event-study SVG with pre-trend badge | CR1 unit-clustered |

### ITS model

For time `t`, post indicator `P_t`, and `time_after = (t - T0) * P_t`:

```
Y_t = b0 + b1 * t + b2 * P_t + b3 * time_after_t + covariates + seasonality + e_t
```

`b2` is the immediate level change at `T0`; `b3` is the change in slope.
Counterfactual projections and absolute/relative effects at horizons use the
delta method for standard errors and 95% confidence intervals.

### DiD model

```
Y_it = unit_i + time_t + beta * (treated_i * post_it) + covariates + e_it
```

`beta` is the ATT. Unit-clustered CR1 standard errors apply the
`G/(G-1) * (N-1)/(N-K)` finite-sample correction.

### Event study

Leads and lags are estimated relative to the adoption date with `tau = -1`
omitted. The pre-trend test is a cluster-robust Wald test that all
coefficients with `tau < -1` are zero.

## JSON output

Every engine emits the same top-level shape:

```json
{
  "engine": "its",
  "n_observations": 48,
  "intervention_time": 25,
  "coefficients": [
    {"term": "post", "estimate": 3.5532, "std_error": 0.9881,
     "t_value": 3.596, "p_value": 0.00081,
     "ci_low": 1.5618, "ci_high": 5.5445}
  ],
  "effects": {"immediate_level_change": {}, "slope_change": {}, "horizons": []},
  "series": {"time": [], "observed": [], "fitted": [], "counterfactual": []}
}
```

## Reproducing the R cross-check

```bash
Rscript examples/r_cross_check.R --emit tests/r_reference_its_did.json
python -m unittest tests.test_r_crosscheck -v
```

See [docs/r-crosscheck.md](docs/r-crosscheck.md) for the exact tolerances and
the R session used.

## Determinism and gallery

```bash
bash scripts/build_gallery.sh
git diff --exit-code -- gallery
```

CI regenerates `gallery/` on every push and fails if one byte changes.

## Related tools

- [Jikeyan tools](https://jikeyan.cn/en/tools/)
- [Jikeyan MESH evidence workspace](https://global.jikeyan.cn/en/mesh/)
- [Downloads](https://jikeyan.cn/download/)
- [jikeyan-research-mcp](https://github.com/871922384/jikeyan-research-mcp)
- [clinical-longitudinal-lmm-cli](https://github.com/871922384/clinical-longitudinal-lmm-cli)
- [clinical-regression-models-cli](https://github.com/871922384/clinical-regression-models-cli)

## Scope and compliance

This is a statistical evaluation tool. It does not diagnose, treat, or
prescribe, and it does not provide clinical recommendations. All example
datasets are synthetic and use `SYN-` identifiers. No real patient data,
hospital names, journal impact metrics, or paywalled content are included.

## Citation

If you use this software, cite it with the metadata in `CITATION.cff`.

## License

MIT. See [LICENSE](LICENSE).
