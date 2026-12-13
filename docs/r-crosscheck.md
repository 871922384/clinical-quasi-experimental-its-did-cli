# R 4.6.1 numerical cross-check

`clinical-its-did` is verified against R 4.6.1 on every CI run. The reference
script is [`examples/r_cross_check.R`](../examples/r_cross_check.R); it uses
only base R, the recommended `nlme` package, and `jsonlite` for serialization.
It does not install or call `sandwich`, `lmtest`, or any other CRAN package:
Newey-West and cluster-robust covariances are rebuilt from the published
formulas in the script itself, which makes the check independent of another
implementation.

## What is checked

| Quantity | R reference | Tolerance |
| --- | --- | --- |
| ITS OLS coefficients, SEs, horizons, delta-method relative CI | `stats::lm` + matrix algebra | 1e-11 |
| Durbin-Watson statistic | `sum(diff(e)^2) / sum(e^2)` | 1e-11 |
| Ljung-Box Q (lag 4) | base `ts` formula | 1e-10 |
| Newey-West Bartlett HAC | formula, `prewhite = FALSE`, `adjust = TRUE`, bandwidth `floor(4*(n/100)^(2/9))` | 1e-11 |
| AR(1) GLS coefficients, SEs, rho, logLik, AIC, BIC | `nlme::gls(correlation = corAR1(form = ~ time))`, ML and REML | 1e-6 |
| CITS coefficients and SEs | `stats::lm` | 1e-11 |
| TWFE DiD ATT and CR1 SE | `stats::lm` + manual CR1 sandwich | 1e-10 |
| Event-study leads and lags, CR1 SEs | `stats::lm` + manual CR1 sandwich | 1e-10 |
| Joint pre-trend Wald/F and p-value | cluster-robust Wald | 1e-10 |

## Two AR(1) references

`nlme::gls` estimates `rho` with `glsControl(tolerance = 1e-6)`, so its
reported `rho` is only located to roughly 1e-6. On models where coefficients
are sensitive to `rho`, that translates into coefficient differences of a few
parts in 10^6 -- larger than the 1e-6 target, even though both fits are at the
same likelihood optimum.

The reference JSON therefore contains two blocks:

- `its_ar1_ml`, `its_ar1_reml`, `its_seasonal_ar1_ml`: the exact `nlme::gls`
  output. These are compared at 1e-6 for `rho`, logLik, AIC, BIC and sigma.
- `*_refined`: the same profile likelihood evaluated by an independent base-R
  implementation with a 1e-14 optimizer. Coefficients and SEs are compared at
  1e-6 against this block.

The Python implementation maximises the same profile likelihood directly, so
it matches the refined optimum to about 1e-8 in `rho` and 3e-7 in coefficients
for the seasonal model, and to better than 1e-8 for the non-seasonal model.

## Reproduce locally

```bash
Rscript examples/r_cross_check.R --emit tests/r_reference_its_did.json
python -m unittest tests.test_r_crosscheck -v
```

If `tests/r_reference_its_did.json` is absent, the cross-check tests are
skipped; CI always generates it first.

## Reference session

```
R version 4.6.1 (2026-06-24)
nlme 3.1.169
jsonlite 2.0.0
```

## Notes on the AR(1) likelihood

For `y ~ N(Xb, sigma^2 R)` with `R_ij = rho^|t_i - t_j|` and `p` columns:

```
ML   = -0.5 * (n*(log(2*pi) + 1) + n*log(S/n)     + log|R|)
REML = -0.5 * (N*(log(2*pi) + log(S/N) + 1)       + log|R| + log|X'R^-1X|)
```

where `S = e'R^-1 e`, `N = n - p`, and `nlme` profiles `sigma^2 = S/n` (ML)
or `S/N` (REML). The variance of `b` uses `S/(n-p)` in both cases, which is
what `nlme::gls` reports. The Python implementation reproduces these
conventions exactly.
