#!/usr/bin/env Rscript
# R 4.6.1 numerical cross-check for clinical-its-did.
#
# Uses only base R plus the recommended packages nlme (AR(1) GLS) and
# jsonlite (JSON output, optional).  The Newey-West and cluster-robust
# covariances are rebuilt from first principles so that the Python
# implementation is checked against the published formulas rather than
# against another library call.
#
# Usage: Rscript examples/r_cross_check.R --emit tests/r_reference_its_did.json
# Run from the repository root.

suppressPackageStartupMessages(library(nlme))

args <- commandArgs(trailingOnly = TRUE)
emit_path <- NULL
if (length(args) >= 1 && args[1] == "--emit") {
  if (length(args) < 2) stop("--emit needs a path")
  emit_path <- args[2]
}

read_example <- function(name) {
  path <- file.path("examples", name)
  if (!file.exists(path)) stop("missing example file: ", path, " (run from repo root)")
  read.csv(path, stringsAsFactors = FALSE)
}

# ---------------------------------------------------------------- helpers ---

nw_vcov <- function(X, e, lag = NULL) {
  n <- nrow(X); k <- ncol(X)
  if (is.null(lag)) lag <- floor(4 * (n / 100)^(2 / 9))
  lag <- min(as.integer(lag), n - 1L)
  bread <- solve(crossprod(X))
  meat <- matrix(0, k, k)
  for (i in seq_len(n)) {
    meat <- meat + (X[i, ] %o% X[i, ]) * e[i]^2
  }
  if (lag >= 1) {
    for (l in seq_len(lag)) {
      w <- 1 - l / (lag + 1)
      for (i in seq.int(l + 1L, n)) {
        meat <- meat + w * (
          (X[i, ] %o% X[i - l, ]) * e[i] * e[i - l] +
          (X[i - l, ] %o% X[i, ]) * e[i - l] * e[i]
        )
      }
    }
  }
  bread %*% meat %*% bread * n / (n - k)
}

cluster_vcov <- function(X, e, groups) {
  n <- nrow(X); k <- ncol(X)
  bread <- solve(crossprod(X))
  meat <- matrix(0, k, k)
  for (g in unique(groups)) {
    idx <- which(groups == g)
    s <- colSums(X[idx, , drop = FALSE] * e[idx])
    meat <- meat + s %o% s
  }
  G <- length(unique(groups))
  bread %*% meat %*% bread * (G / (G - 1)) * ((n - 1) / (n - k))
}

fit_block <- function(m, V = NULL) {
  if (is.null(V)) V <- vcov(m)
  b <- coef(m)
  se <- sqrt(diag(V))
  tstat <- b / se
  df <- m$df.residual
  p <- 2 * pt(-abs(tstat), df)
  crit <- qt(0.975, df)
  list(
    coef = as.list(b),
    se = as.list(se),
    t = as.list(tstat),
    p = as.list(p),
    ci_low = as.list(b - crit * se),
    ci_high = as.list(b + crit * se),
    rss = sum(resid(m)^2),
    sigma = summary(m)$sigma,
    df_residual = df,
    r_squared = summary(m)$r.squared
  )
}

dw_stat <- function(e) sum(diff(e)^2) / sum(e^2)

lb_stat <- function(e, lags = 4) {
  n <- length(e); em <- mean(e); den <- sum((e - em)^2)
  q <- 0
  for (k in seq_len(lags)) {
    r <- sum((e[(k + 1):n] - em) * (e[1:(n - k)] - em)) / den
    q <- q + r^2 / (n - k)
  }
  q * n * (n + 2)
}

its_design <- function(d, season = FALSE) {
  t0 <- min(d$time[d$post == 1])
  d$time_after <- (d$time - t0) * d$post
  if (season) {
    d$s1 <- sin(2 * pi * d$time / 12)
    d$c1 <- cos(2 * pi * d$time / 12)
  }
  d
}

its_effects <- function(m, V, d, horizons = c(3, 6, 12)) {
  t0 <- min(d$time[d$post == 1])
  b <- coef(m)
  X <- model.matrix(m)
  nm <- colnames(X)
  crit <- qt(0.975, m$df.residual)
  out <- list(
    immediate_level_change = list(
      estimate = unname(b["post"]),
      se = unname(sqrt(V["post", "post"])),
      ci_low = unname(b["post"] - crit * sqrt(V["post", "post"])),
      ci_high = unname(b["post"] + crit * sqrt(V["post", "post"]))
    ),
    slope_change = list(
      estimate = unname(b["time_after"]),
      se = unname(sqrt(V["time_after", "time_after"])),
      ci_low = unname(b["time_after"] - crit * sqrt(V["time_after", "time_after"])),
      ci_high = unname(b["time_after"] + crit * sqrt(V["time_after", "time_after"]))
    ),
    horizons = list()
  )
  for (h in horizons) {
    th <- t0 + h - 1
    cf_row <- setNames(numeric(length(nm)), nm)
    cf_row["(Intercept)"] <- 1
    cf_row["time"] <- th
    if ("s1" %in% nm) {
      cf_row["s1"] <- sin(2 * pi * th / 12)
      cf_row["c1"] <- cos(2 * pi * th / 12)
    }
    eff_row <- cf_row
    eff_row["post"] <- 1
    eff_row["time_after"] <- h - 1
    dvec <- eff_row - cf_row
    est <- sum(dvec * b)
    cf <- sum(cf_row * b)
    se <- sqrt(as.numeric(t(dvec) %*% V %*% dvec))
    grad <- (dvec / cf - est * cf_row / cf^2) * 100
    se_rel <- sqrt(as.numeric(t(grad) %*% V %*% grad))
    rel <- est / cf * 100
    out$horizons[[length(out$horizons) + 1]] <- list(
      horizon = h, time = th, counterfactual = cf, absolute_effect = est,
      absolute_se = se, relative_percent = rel, relative_se = se_rel,
      relative_ci_low = rel - crit * se_rel, relative_ci_high = rel + crit * se_rel
    )
  }
  out
}

# ---------------------------------------------------------------- ITS OLS ---

d_its <- read_example("its_hand_hygiene_monthly.csv")
d_its <- its_design(d_its)
m_its <- lm(outcome ~ time + post + time_after, data = d_its)
X_its <- model.matrix(m_its); e_its <- resid(m_its)
V_its <- vcov(m_its)
V_nw <- nw_vcov(X_its, e_its)

d_sea <- read_example("its_seasonal_antibiotic_ddd.csv")
d_sea <- its_design(d_sea, season = TRUE)
m_sea <- lm(outcome ~ time + post + time_after + s1 + c1, data = d_sea)

gls_ml <- gls(outcome ~ time + post + time_after, data = d_its,
              correlation = corAR1(form = ~ time), method = "ML")
gls_reml <- gls(outcome ~ time + post + time_after, data = d_its,
                correlation = corAR1(form = ~ time), method = "REML")
gls_sea_ml <- gls(outcome ~ time + post + time_after + s1 + c1, data = d_sea,
                  correlation = corAR1(form = ~ time), method = "ML")

rho_of <- function(m) as.numeric(coef(m$modelStruct$corStruct, unconstrained = FALSE))
gls_block <- function(m) {
  list(
    coef = as.list(coef(m)),
    se = as.list(sqrt(diag(vcov(m)))),
    rho = rho_of(m),
    log_likelihood = as.numeric(logLik(m)),
    aic = as.numeric(AIC(m)),
    bic = as.numeric(BIC(m)),
    sigma = m$sigma
  )
}

# nlme's default glsControl(tolerance = 1e-6) locates rho only to roughly
# 1e-6, which is enough for reporting but not for comparing coefficients at
# 1e-10.  Recompute the exact profile-likelihood optimum in base R so the
# cross-check also exercises the closed-form arithmetic directly.
refine_gls <- function(formula, data, method) {
  mf <- model.frame(formula, data)
  X <- model.matrix(formula, mf)
  y <- model.response(mf)
  tt <- data$time
  n <- nrow(X); p <- ncol(X)
  profile <- function(rho) {
    R <- rho^abs(outer(tt, tt, "-"))
    Ri <- solve(R)
    XtRiX <- crossprod(X, Ri %*% X)
    beta <- solve(XtRiX, crossprod(X, Ri %*% y))
    e <- as.numeric(y - X %*% beta)
    S <- as.numeric(t(e) %*% Ri %*% e)
    ldR <- as.numeric(determinant(R, logarithm = TRUE)$modulus)
    ldX <- as.numeric(determinant(XtRiX, logarithm = TRUE)$modulus)
    if (method == "ML") {
      ll <- -0.5 * (n * (log(2 * pi) + 1) + n * log(S / n) + ldR)
      s2 <- S / n
    } else {
      N <- n - p
      ll <- -0.5 * (N * (log(2 * pi) + log(S / N) + 1) + ldR + ldX)
      s2 <- S / N
    }
    list(ll = ll, beta = beta, Ri = Ri, XtRiX = XtRiX, S = S, s2 = s2,
         ldR = ldR, ldX = ldX)
  }
  grid <- seq(-0.98, 0.98, by = 0.02)
  vals <- vapply(grid, function(r) profile(r)$ll, numeric(1))
  best <- grid[which.max(vals)]
  lo <- max(-0.999, best - 0.03); hi <- min(0.999, best + 0.03)
  opt <- optimize(function(r) -profile(r)$ll, c(lo, hi), tol = 1e-14)
  rho <- opt$minimum
  fit <- profile(rho)
  df_models <- p + 2
  cn <- colnames(X)
  s2_vcov <- fit$S / (n - p)
  list(
    coef = setNames(as.list(as.numeric(fit$beta)), cn),
    se = setNames(as.list(sqrt(diag(solve(fit$XtRiX) * s2_vcov))), cn),
    rho = rho,
    log_likelihood = fit$ll,
    aic = -2 * fit$ll + 2 * df_models,
    bic = -2 * fit$ll + df_models * log(if (method == "ML") n else n - p),
    sigma = sqrt(fit$s2)
  )
}

# -------------------------------------------------------------------- CITS ---

d_cits <- read_example("cits_amr_stewardship.csv")
d_cits <- d_cits[order(d_cits$time, d_cits$group), ]
t0_cits <- min(d_cits$time[d_cits$post == 1])
d_cits$time_after <- (d_cits$time - t0_cits) * d_cits$post
d_cits$time_group <- d_cits$time * d_cits$group
d_cits$post_group <- d_cits$post * d_cits$group
d_cits$time_after_group <- d_cits$time_after * d_cits$group
m_cits <- lm(outcome ~ time + group + post + time_group + post_group +
               time_after + time_after_group, data = d_cits)

# --------------------------------------------------------------------- DiD ---

d_did <- read_example("did_readmission_panel.csv")
m_did <- lm(outcome ~ factor(unit) + factor(time) + treated:post, data = d_did)
X_did <- model.matrix(m_did)
V_did <- cluster_vcov(X_did, resid(m_did), d_did$unit)
did_b <- coef(m_did)["treated:post"]
did_se <- sqrt(V_did["treated:post", "treated:post"])
did_df <- m_did$df.residual
did_t <- unname(did_b / did_se)

# -------------------------------------------------------------- event study ---

t0_did <- min(d_did$time[d_did$post == 1 & d_did$treated == 1])
d_did$tau <- d_did$time - t0_did
taus <- sort(unique(d_did$tau))
taus <- taus[taus != -1]
dummy_names <- character(0)
for (tau in taus) {
  nm <- paste0("ev_", ifelse(tau < 0, "m", "p"), abs(tau))
  d_did[[nm]] <- as.integer(d_did$treated == 1 & d_did$tau == tau)
  dummy_names <- c(dummy_names, nm)
}
f_es <- as.formula(paste("outcome ~ factor(unit) + factor(time) +",
                         paste(dummy_names, collapse = " + ")))
m_es <- lm(f_es, data = d_did)
X_es <- model.matrix(m_es)
V_es <- cluster_vcov(X_es, resid(m_es), d_did$unit)
b_es <- coef(m_es)[dummy_names]
se_es <- sqrt(diag(V_es))[dummy_names]
crit_es <- qt(0.975, m_es$df.residual)
pre_idx <- which(taus < -1)
Rmat <- matrix(0, nrow = length(pre_idx), ncol = length(coef(m_es)))
colnames(Rmat) <- names(coef(m_es))
Rmat[cbind(seq_along(pre_idx), match(dummy_names[pre_idx], names(coef(m_es))))] <- 1
Rb <- Rmat %*% coef(m_es)
RVR <- Rmat %*% V_es %*% t(Rmat)
wald <- as.numeric(t(Rb) %*% solve(RVR) %*% Rb)
q <- length(pre_idx)
Fstat <- wald / q
Fp <- pf(Fstat, q, m_es$df.residual, lower.tail = FALSE)

# -------------------------------------------------------------------- build ---

ref <- list(
  meta = list(
    r_version = R.version.string,
    nlme_version = as.character(packageVersion("nlme")),
    t0_its = min(d_its$time[d_its$post == 1]),
    t0_cits = min(d_cits$time[d_cits$post == 1]),
    t0_did = t0_did,
    horizons = c(3, 6, 12)
  ),
  its_ols = c(fit_block(m_its, V_its),
              list(durbin_watson = dw_stat(e_its), ljung_box_q = lb_stat(e_its)),
              list(effects = its_effects(m_its, V_its, d_its))),
  its_newey_west = c(fit_block(m_its, V_nw),
                     list(effects = its_effects(m_its, V_nw, d_its))),
  its_ar1_ml = gls_block(gls_ml),
  its_ar1_reml = gls_block(gls_reml),
  its_seasonal_ar1_ml = gls_block(gls_sea_ml),
  its_ar1_ml_refined = refine_gls(outcome ~ time + post + time_after, d_its, "ML"),
  its_ar1_reml_refined = refine_gls(outcome ~ time + post + time_after, d_its, "REML"),
  its_seasonal_ar1_ml_refined =
    refine_gls(outcome ~ time + post + time_after + s1 + c1, d_sea, "ML"),
  its_seasonal_ols = fit_block(m_sea),
  cits_ols = c(fit_block(m_cits),
               list(durbin_watson = dw_stat(resid(m_cits)))),
  did_att = list(
    estimate = unname(did_b), se = unname(did_se), t = did_t,
    df_residual = did_df,
    ci_low = unname(did_b - qt(0.975, did_df) * did_se),
    ci_high = unname(did_b + qt(0.975, did_df) * did_se),
    r_squared = summary(m_did)$r.squared
  ),
  event_study = list(
    taus = taus,
    estimate = unname(b_es),
    se = unname(se_es),
    ci_low = unname(b_es - crit_es * se_es),
    ci_high = unname(b_es + crit_es * se_es),
    pre_trend_F = Fstat,
    pre_trend_df_num = q,
    pre_trend_df_den = m_es$df.residual,
    pre_trend_p = Fp
  )
)

if (is.null(emit_path)) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    cat(jsonlite::toJSON(ref, auto_unbox = TRUE, digits = NA, pretty = TRUE))
  } else {
    str(ref)
  }
} else {
  dir.create(dirname(emit_path), showWarnings = FALSE, recursive = TRUE)
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::write_json(ref, emit_path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  } else {
    stop("jsonlite is required to emit the reference JSON")
  }
  cat("wrote", emit_path, "\n")
}
